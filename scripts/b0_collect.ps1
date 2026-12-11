<#
===============================================================================
  b0_collect.ps1  --  collect the arm results from the JSON files (read only)
===============================================================================

  Usage
  -----
      powershell -ExecutionPolicy Bypass -File scripts\b0_collect.ps1
      powershell -ExecutionPolicy Bypass -File scripts\b0_collect.ps1 -Verify
      powershell -ExecutionPolicy Bypass -File scripts\b0_collect.ps1 -Only ca-grqc,facebook

  Safe to run at any time, including while a run is in progress: it only
  READS experiments/results/gim_*.json.  It writes no checkpoint and calls no
  python.

  What it produces
  ----------------
  1. logs_B0\B0_budget.csv -- one row per run, with the budget columns
         cand  F_evals  sigma_evals  vphi_evals  mc_sims  train_s
     so that candidate count, Monte-Carlo budget and runtime are all measured
     quantities rather than analytic estimates.
  2. mean +- std per dataset.
  3. -Verify: five integrity checks, read from the STRUCTURED JSON rather than
     by regex over the logs.

  What -Verify checks, and why each one earns its place
  ----------------------------------------------------
  V1  Phase 1 must report mc_sims > 0.
      diffusion/ic_model.py is reached only through utils/evaluation.py.  If
      the instrumented copy is missing on the machine that ran the job, the
      counter is 0 and NOTHING reports an error: the budget table still
      prints, it is just short by about 98,600 sims (email-eu-core: 986 nodes
      x T=100).  This is the quietest failure mode in the pipeline.
      EXCEPTION: under b0.ps1 -SkipP1, Phase 1 is loaded from a checkpoint, so
      a P1 counter of 0 is legitimate.  V1 then checks Phase 2 instead, which
      also goes through ic_model.py, so the guard is not lost.  The two cases
      are told apart from logs_B0\B0_p1_manifest.csv, written by b0.ps1; with
      no manifest it falls back to (counter == 0 && P1 time < 20s) and says
      explicitly that this is an inference.
  V2  Phase 2 and Phase 4 must have a non-zero counter, i.e. the phase really
      ran instead of being restored from an old checkpoint.
  V3  arm_config must be identical across every run except for global_seed.
      This is the most important check: it is what proves the runs being
      averaged share one configuration, in particular the candidate count and
      the Monte-Carlo budget.  train_gim.py reads arm_config from cfg at the
      END of a run, so it also catches a cfg mutated mid-process (for example
      ablation_major1_elbo.py editing cfg after parse_args) -- something the
      logged command line would not show.
  V4  code_version.source.core must match across runs, i.e. every arm ran on
      the same code.  A content hash answers this even with no git available
      and even on a dirty tree, where a commit id plus dirty=True answers
      nothing.
  V5  If any run shared Phase 1, then every seed of that dataset must have
      loaded exactly ONE h_v (compared by SHA-256 in the manifest).  V5 also
      reports when arm_config fails to record the skip: train_gim.py:2347-2370
      has p1_skip_training only and no skip_p1, so V3 alone would still PASS
      with seed 42 training P1 and seeds 43/44 loading it back.

  A V3/V4 mismatch does not by itself make the script exit non-zero when it
  only concerns an older run; it prints which run differs in which column.
#>

[CmdletBinding()]
param(
    # Both take a raw string and split it by hand.  With `powershell -File ...`,
    # `-Seeds 42,43` arrives as ONE string "42,43"; declaring [int[]] would let
    # PowerShell culture-parse it (comma = thousands separator) into @(4243)
    # with no error printed.  Likewise `-Only ca-grqc,lastfm` under [string[]]
    # becomes the single element "ca-grqc,lastfm", which -notcontains never
    # matches, giving a silently EMPTY report.
    [string[]] $Only       = @(),
    [string[]] $Seeds      = @('42', '43', '44'),
    [switch]   $Verify,
    [string]   $ResultsDir = 'experiments/results',
    [string]   $LogDir     = 'logs_B0',
    [string]   $Csv
)

$ErrorActionPreference = 'Continue'

# --- split and validate the list-shaped parameters ---------------------------
function Split-Tokens([string[]]$Raw) {
    $out = @()
    foreach ($tok in $Raw) {
        foreach ($piece in ($tok -split '[,;\s]+')) {
            if ($piece -ne '' -and $out -notcontains $piece) { $out += $piece }
        }
    }
    return $out
}

$Only = Split-Tokens $Only

$SeedList = @()
foreach ($piece in (Split-Tokens $Seeds)) {
    if ($piece -notmatch '^[0-9]+$') {
        Write-Host "[ABORT] seed is not an integer: '$piece'" -ForegroundColor Red
        exit 2
    }
    $v = [int]$piece
    if ($v -gt 9999) {
        Write-Host "[ABORT] seed = $v exceeds 9999." -ForegroundColor Red
        exit 2
    }
    if ($SeedList -notcontains $v) { $SeedList += $v }
}
if ($SeedList.Count -eq 0) {
    Write-Host "[ABORT] no valid seed" -ForegroundColor Red
    exit 2
}
$Seeds = $null   # from here on use $SeedList only

$ORDER = @('ca-grqc', 'ca-hepth', 'email-eu-core', 'lastfm', 'facebook', 'epinions')
$K = @{
    'ca-grqc' = 20; 'ca-hepth' = 20; 'email-eu-core' = 10
    'lastfm'  = 50; 'facebook' = 20; 'epinions'      = 50
}
if (-not $Csv) { $Csv = Join-Path $LogDir 'B0_budget.csv' }

function Say([string]$m, [string]$col = 'Gray') { Write-Host $m -ForegroundColor $col }
function Rule([string]$col = 'Cyan') { Write-Host ('=' * 78) -ForegroundColor $col }

# PSCustomObject from ConvertFrom-Json: some field names contain brackets or
# spaces, so go through PSObject.Properties instead of dot syntax.
function Get-Prop($obj, [string]$name) {
    if ($null -eq $obj) { return $null }
    $p = $obj.PSObject.Properties[$name]
    if ($null -eq $p) { return $null }
    return $p.Value
}

function Get-Num($v) {
    if ($null -eq $v) { return 0 }
    try { return [double]$v } catch { return 0 }
}

# ---------------------------------------------------------------------------
#  Phase-1 manifest  (written by b0.ps1 -SkipP1)
# ---------------------------------------------------------------------------
#  Needed because arm_config in the result file does NOT record skip_p1
#  (train_gim.py:2347-2370 has p1_skip_training, which is a different
#  thing).  Without this manifest V3 would still PASS even if seed 42
#  trained P1 while seeds 43/44 loaded it back -- a protocol difference
#  invisible in the result file itself.
$p1Manifest = Join-Path $LogDir 'B0_p1_manifest.csv'
$P1MAP = @{}        # "ds|seed" -> @{ mode; sha; src }
if (Test-Path $p1Manifest) {
    foreach ($m in (Import-Csv $p1Manifest)) {
        # re-running the same (ds,seed) appends, so the later row wins -> take latest
        $P1MAP["$($m.dataset)|$($m.seed)"] = @{
            mode = $m.p1_mode; sha = $m.p1_sha; src = $m.p1_src
        }
    }
    Say "  [p1] read $($P1MAP.Count) records from $p1Manifest" DarkGray
}

# No manifest -> infer.  Loading h_v takes under a second while training
# GATv2 takes minutes, so counter == 0 together with a very short P1 time is
# almost certainly a skip, whereas counter == 0 with a long P1 time really
# does mean the instrumentation is missing.
$P1_SKIP_SEC = 20.0

function Get-P1Info([string]$ds, [int]$seed, [double]$p1Sec, [double]$p1Counters) {
    $hit = $P1MAP["$ds|$seed"]
    if ($hit) { return @{ mode = $hit.mode; sha = $hit.sha; src = $hit.src; guessed = $false } }
    if ($p1Counters -le 0 -and $p1Sec -lt $P1_SKIP_SEC) {
        return @{ mode = 'skipped?'; sha = ''; src = ''; guessed = $true }
    }
    return @{ mode = 'computed'; sha = ''; src = ''; guessed = $true }
}

# ---------------------------------------------------------------------------
#  Read every result file
# ---------------------------------------------------------------------------
$rows    = @()
$missing = @()

foreach ($ds in $ORDER) {
    if ($Only.Count -gt 0 -and $Only -notcontains $ds) { continue }
    $k = $K[$ds]
    foreach ($s in $SeedList) {
        $p = Join-Path $ResultsDir "gim_${ds}_k${k}_seed${s}.json"
        if (-not (Test-Path $p)) { $missing += "$ds seed $s"; continue }
        try {
            $j = Get-Content $p -Raw | ConvertFrom-Json
        } catch {
            Say "[WARN] cannot read $p : $($_.Exception.Message)" Yellow
            continue
        }

        $bTot  = Get-Prop (Get-Prop $j 'run_budget') 'total'
        $bPh   = Get-Prop (Get-Prop $j 'run_budget') 'by_phase'
        $src   = Get-Prop (Get-Prop $j 'code_version') 'source'
        $pt    = Get-Prop $j 'phase_times_s'
        $trainS = 0.0
        $p1Sec  = 0.0
        if ($pt) {
            foreach ($pp in $pt.PSObject.Properties) {
                $trainS += (Get-Num $pp.Value)
                if ($pp.Name -like 'P1*') { $p1Sec = Get-Num $pp.Value }
            }
        }

        # Phase-1 counter on its own, used both by V1 and to infer the mode
        $p1Row  = Get-Prop $bPh 'P1 (GNN embed)'
        $p1Cnt  = (Get-Num (Get-Prop $p1Row 'mc_sims')) + (Get-Num (Get-Prop $p1Row 'candidates'))
        $p1Info = Get-P1Info $ds $s $p1Sec $p1Cnt

        $rows += [pscustomobject]@{
            dataset     = $ds
            k           = $k
            seed        = $s
            F           = Get-Num (Get-Prop $j 'F_score')
            method      = Get-Prop $j 'inference_method'
            cand        = Get-Num (Get-Prop $bTot 'candidates')
            F_evals     = Get-Num (Get-Prop $bTot 'F_evals')
            sigma_evals = Get-Num (Get-Prop $bTot 'sigma_evals')
            vphi_evals  = Get-Num (Get-Prop $bTot 'vphi_evals')
            mc_sims     = Get-Num (Get-Prop $bTot 'mc_sims')
            p1_mode     = $p1Info.mode
            p1_sha      = $p1Info.sha
            p1_src      = $p1Info.src
            p1_s        = [math]::Round($p1Sec, 1)
            train_s     = [math]::Round($trainS, 1)
            total_s     = Get-Num (Get-Prop $j 'elapsed_total_s')
            commit      = Get-Prop (Get-Prop $j 'code_version') 'commit'
            dirty       = Get-Prop (Get-Prop $j 'code_version') 'dirty'
            src_core    = Get-Prop $src 'core'
            src_nfiles  = Get-Num (Get-Prop $src 'n_files')
            # kept for -Verify; Export-Csv drops it (not listed in -Property)
            _by_phase   = $bPh
            _arm        = Get-Prop $j 'arm_config'
            _path       = $p
            _p1_cnt     = $p1Cnt
            _p1_guessed = $p1Info.guessed
        }
    }
}

if ($rows.Count -eq 0) {
    Say ''
    Say "[empty] no gim_*.json file in $ResultsDir matches the given filter." Yellow
    if ($missing.Count -gt 0) { Say "        missing: $($missing -join ', ')" DarkGray }
    exit 0
}

# ---------------------------------------------------------------------------
#  CSV
# ---------------------------------------------------------------------------
if (-not (Test-Path $LogDir)) { New-Item $LogDir -ItemType Directory -Force | Out-Null }
$cols = @('dataset', 'k', 'seed', 'F', 'method', 'cand', 'F_evals', 'sigma_evals',
          'vphi_evals', 'mc_sims', 'p1_mode', 'p1_sha', 'p1_src', 'p1_s',
          'train_s', 'total_s', 'commit', 'dirty',
          'src_core', 'src_nfiles')
$rows | Select-Object -Property $cols |
        Export-Csv -Path $Csv -NoTypeInformation -Encoding UTF8

Say ''
Rule
Say "  B0 collect -- $($rows.Count) runs" Cyan
Rule
$rows | Select-Object dataset, seed, F, cand, mc_sims, p1_mode, p1_s, train_s, method |
        Format-Table -AutoSize | Out-String | Write-Host
Say "  [csv] $Csv" Green
if ($missing.Count -gt 0) {
    Say "  [missing] $($missing.Count) runs not yet available: $($missing -join ', ')" Yellow
}

# ---------------------------------------------------------------------------
#  Per-dataset mean +- std
# ---------------------------------------------------------------------------
Say ''
Say '  Table 3 (std = variation across REAL seeds, after the final eval uses global_seed):' Cyan
foreach ($g in ($rows | Group-Object dataset)) {
    $fs = @($g.Group | ForEach-Object { [double]$_.F })
    $mu = ($fs | Measure-Object -Average).Average
    $sd = 0.0
    if ($fs.Count -gt 1) {
        $ss = ($fs | ForEach-Object { ($_ - $mu) * ($_ - $mu) } | Measure-Object -Sum).Sum
        $sd = [math]::Sqrt($ss / ($fs.Count - 1))
    }
    $note = ''
    if ($fs.Count -lt $SeedList.Count) { $note = "  (incomplete: n=$($fs.Count)/$($SeedList.Count))" }
    $shared = @($g.Group | Where-Object { $_.p1_mode -like 'shared*' -or $_.p1_mode -eq 'skipped?' })
    if ($shared.Count -gt 0) { $note += "  [P1 SHARED x$($shared.Count) -> std does NOT include P1 variance]" }
    $col = 'Gray'
    if ($shared.Count -gt 0) { $col = 'Yellow' }
    Say ("    {0,-16} {1,10:F4} +- {2,-8:F4} n={3}{4}" -f $g.Name, $mu, $sd, $fs.Count, $note) $col
}

$anyShared = @($rows | Where-Object { $_.p1_mode -like 'shared*' -or $_.p1_mode -eq 'skipped?' })
if ($anyShared.Count -gt 0) {
    Say ''
    Say '  [!] Some datasets share h_v across seeds (-SkipP1).' Yellow
    Say '      P1 depends on the seed: train_gim.py:1816 calls torch.manual_seed(global_seed)' Yellow
    Say '      before Phase 1 (:1833), and run_phase1() takes no seed of its own (:354).' Yellow
    Say '      So for those datasets, std is the variance of P2-P4 over ONE fixed' Yellow
    Say '      representation, NOT the variance of the whole pipeline. Two consequences:' Yellow
    Say '        1. the Table 3 caption must state this explicitly;' Yellow
    Say '        2. if another dataset lets every seed compute its own P1, then two rows in' Yellow
    Say '           the SAME TABLE are measuring two different quantities.' Yellow
    Say ("      Runs: " + (($anyShared | ForEach-Object { "$($_.dataset)/s$($_.seed)" }) -join ' ')) Yellow
}

Say ''
Say '  Note: ca-GrQc will still show +-0.000, and that is CORRECT -- with alpha=0.5 and |c|=2,' DarkGray
Say '  1 >= 1.0 is deterministic, so the metric has no MC noise. State this in the caption' DarkGray
Say '  instead of leaving the reviewer to guess.' DarkGray

# ---------------------------------------------------------------------------
#  -Verify
# ---------------------------------------------------------------------------
if (-not $Verify) {
    Say ''
    Say '  Add -Verify to check integrity (P1 mc_sims, arm_config drift, code hash).' DarkGray
    exit 0
}

Say ''
Rule
Say '  -Verify' Cyan
Rule

$problems = @()

# --- V1 + V2 : per-phase counters ----------------------------------------
foreach ($r in $rows) {
    $tag = "$($r.dataset) seed $($r.seed)"
    if ($null -eq $r._by_phase) {
        $problems += "$tag : has no run_budget.by_phase => utils/run_counters.py was not copied to the machine that ran this job"
        continue
    }
    # A skipped P1 legitimately has counter 0.  That must not raise an error, but
    # it must not pass in silence either: dropping P1 would also drop the guard
    # that catches a missing diffusion/ic_model.py.  So when P1 is skipped, V1
    # switches to P2, which also goes through ic_model.py, and a non-zero P2
    # mc_sims still proves the instrumentation is intact.
    $p1Skipped = ($r.p1_mode -like 'shared*') -or ($r.p1_mode -eq 'own') -or ($r.p1_mode -eq 'skipped?')

    # The flat list is deliberate: PowerShell flattens @(@('a','b')) to
    # @('a','b'), so an "array of pairs" is only safe with two or more pairs.
    # With a single pair $pair[0] returns the first CHARACTER ('P') and the
    # error surfaces as "by_phase missing 'P'", which is hard to diagnose.
    $phases = @('P2 (D_traj)', 'P4 (CEM+loops)')
    if (-not $p1Skipped) { $phases = @('P1 (GNN embed)') + $phases }

    foreach ($ph in $phases) {
        $row = Get-Prop $r._by_phase $ph
        if ($null -eq $row) {
            $problems += "$tag : by_phase is missing '$ph'"
            continue
        }
        $sims = Get-Num (Get-Prop $row 'mc_sims')
        $cnd  = Get-Num (Get-Prop $row 'candidates')
        if ($sims -le 0 -and $cnd -le 0) {
            if ($ph -like 'P1*') {
                $problems += ("$tag : P1 has mc_sims=0 AND candidates=0 => diffusion/ic_model.py " +
                              "is not instrumented on that machine; the budget is silently under-counted " +
                              "(~98,600 sims for email-eu-core alone)")
            } else {
                $problems += "$tag : '$ph' has counter = 0 => the phase did not run (old checkpoint restored?)"
            }
        }
    }

    if ($p1Skipped) {
        $p2 = Get-Prop $r._by_phase 'P2 (D_traj)'
        if ((Get-Num (Get-Prop $p2 'mc_sims')) -le 0) {
            $problems += ("$tag : P1 was skipped ($($r.p1_mode)) AND P2 mc_sims=0 => nothing left that " +
                          "proves diffusion/ic_model.py is instrumented. Run once without -SkipP1 " +
                          "to check, or copy ic_model.py again.")
        }
        if ($r._p1_guessed) {
            $problems += ("$tag : p1_mode='$($r.p1_mode)' is a GUESS (P1 counter=0, P1 took only $($r.p1_s)s) " +
                          "because there is no record in B0_p1_manifest.csv. Run through b0.ps1 to get a manifest; " +
                          "otherwise it cannot be proven that this is an intentional skip rather than missing instrumentation.")
        }
    }
}

# --- V3 : arm_config drift -----------------------------------------------
$IGNORE = @('global_seed')
function Get-ArmKey($arm) {
    if ($null -eq $arm) { return $null }
    $h = [ordered]@{}
    foreach ($p in ($arm.PSObject.Properties | Sort-Object Name)) {
        if ($IGNORE -contains $p.Name) { continue }
        $v = $p.Value
        if ($v -is [System.Array]) { $v = '[' + (($v | ForEach-Object { "$_" }) -join ',') + ']' }
        $h[$p.Name] = "$v"
    }
    return ($h.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ';'
}

$armed = @($rows | Where-Object { $null -ne $_._arm })
if ($armed.Count -eq 0) {
    $problems += 'no run has arm_config => cannot check drift (old train_gim.py?)'
} else {
    # The @(...) is REQUIRED: with only one group, Group-Object returns a single
    # GroupInfo rather than an array, so $groups.Count would read the Count OF
    # THAT GROUPINFO (the number of runs in it) instead of the number of groups.
    # The "-eq 1" test would then be wrong for every case with two or more runs,
    # and the most important check of -Verify would never PASS.
    $groups = @($armed | Group-Object { Get-ArmKey $_._arm })
    if ($groups.Count -eq 1) {
        Say "  [V3 ok] $($armed.Count) runs use the SAME arm_config (except global_seed)" Green
    } else {
        Say "  [V3 MISMATCH] $($groups.Count) different configurations among $($armed.Count) runs:" Red
        # treat the largest group as the reference and print each differing field
        $ref = $groups | Sort-Object { $_.Count } -Descending | Select-Object -First 1
        $refMap = @{}
        foreach ($kv in ($ref.Name -split ';')) {
            $i = $kv.IndexOf('=')
            if ($i -gt 0) { $refMap[$kv.Substring(0, $i)] = $kv.Substring($i + 1) }
        }
        Say ("     reference (largest group, $($ref.Count) runs): " +
             (($ref.Group | ForEach-Object { "$($_.dataset)/s$($_.seed)" }) -join ' ')) DarkGray
        foreach ($g in $groups) {
            if ($g.Name -eq $ref.Name) { continue }
            $who = ($g.Group | ForEach-Object { "$($_.dataset)/s$($_.seed)" }) -join ' '
            Say "     differs: $who" Yellow
            foreach ($kv in ($g.Name -split ';')) {
                $i = $kv.IndexOf('=')
                if ($i -le 0) { continue }
                $kk = $kv.Substring(0, $i); $vv = $kv.Substring($i + 1)
                if ($refMap.ContainsKey($kk) -and $refMap[$kk] -ne $vv) {
                    Say ("        {0,-26} {1}  ->  {2}" -f $kk, $refMap[$kk], $vv) Yellow
                }
            }
        }
        Say ('     => std computed over these runs mixes seed variance with ' +
             'hyperparameter variance. This is exactly the M1 flaw criticised in the old Table 3.') Red
        $problems += 'arm_config is not uniform across runs (see the V3 details above)'
    }

    # k and n_loops may legitimately differ per dataset -> check within a dataset
    foreach ($g in ($armed | Group-Object dataset)) {
        $kk = @($g.Group | ForEach-Object { Get-Num (Get-Prop $_._arm 'k') } | Sort-Object -Unique)
        if ($kk.Count -gt 1) { $problems += "$($g.Name) : k is not uniform ($($kk -join '/'))" }
    }
}

# --- V4 : same code revision ---------------------------------------------
$hashes = @($rows | Where-Object { $_.src_core } | Group-Object src_core)
if ($hashes.Count -eq 0) {
    $problems += ('no run has code_version.source.core => old utils/run_counters.py ' +
                  '(missing source_fingerprint); cannot prove the arms ran the same code')
} elseif ($hashes.Count -eq 1) {
    $nf = $hashes[0].Group[0].src_nfiles
    Say "  [V4 ok] every run has the same code hash: $($hashes[0].Name) ($nf .py)" Green
    if ($hashes[0].Count -lt $rows.Count) {
        $problems += ("$($rows.Count - $hashes[0].Count) runs have no src_core " +
                      "(run with an old train_gim.py) => coverage is incomplete")
    }
} else {
    Say "  [V4 MISMATCH] $($hashes.Count) different code versions:" Yellow
    foreach ($h in $hashes) {
        Say ("     $($h.Name)  <-  " + (($h.Group | ForEach-Object { "$($_.dataset)/s$($_.seed)" }) -join ' ')) Yellow
    }
    Say '     If you only edited .ps1 scripts / baselines, core does not change; a change in core means' DarkGray
    Say '     a file on the compute path changed between runs.' DarkGray
    $problems += 'code_version.source.core is not uniform across runs'
}

# --- V5 : if Phase 1 was shared, exactly one h_v must be shared -----------
# Group by dataset over ALL rows, then look only at datasets with at least
# one shared run.  The computed run of that dataset has to be included,
# because it is the SOURCE of the h_v: "seed 42 trains, 43/44 load it back"
# is how -SkipP1 normally works, and what needs proving is that all three
# used ONE h_v.
$p1Any = @($rows | Where-Object { $_.p1_mode -like 'shared*' -or $_.p1_mode -eq 'skipped?' })
if ($p1Any.Count -eq 0) {
    Say '  [V5 --] no run shares P1 => every seed learns its own representation (valid for Table 3)' Green
} else {
    $sharedDs = @($p1Any | ForEach-Object { $_.dataset } | Sort-Object -Unique)
    foreach ($ds in $sharedDs) {
        $grp  = @($rows | Where-Object { $_.dataset -eq $ds })
        $shas = @($grp | ForEach-Object { $_.p1_sha } | Where-Object { $_ } | Sort-Object -Unique)

        if ($shas.Count -eq 0) {
            $problems += ("$ds : has runs that share P1 but no p1_sha => cannot prove " +
                          "that the seeds used the same h_v. Run through b0.ps1 -SkipP1 (it records the sha " +
                          "in B0_p1_manifest.csv) instead of calling train_gim.py directly.")
        } elseif ($shas.Count -eq 1) {
            Say ("  [V5 ok] $ds : $($grp.Count) runs share one h_v  sha=$($shas[0])") Green
            Say ("          mode: " + (($grp | ForEach-Object { "s$($_.seed)=$($_.p1_mode)" }) -join ' ')) DarkGray
        } else {
            Say "  [V5 MISMATCH] $ds : $($shas.Count) different h_v versions despite being declared as shared P1:" Red
            foreach ($r in $grp) {
                Say ("     seed $($r.seed)  mode=$($r.p1_mode)  sha=$(if ($r.p1_sha) { $r.p1_sha } else { '(empty)' })  src=$($r.p1_src)") Yellow
            }
            $problems += ("$ds : the seeds used $($shas.Count) different h_v => the experiment description " +
                          "('same representation, different search seed') would be wrong. Delete the h_v of this dataset " +
                          "and re-run all 3 seeds to make them consistent.")
        }

        # every shared run must point back to the same source seed
        $srcs = @($grp | Where-Object { $_.p1_mode -like 'shared*' } |
                  ForEach-Object { $_.p1_src } | Where-Object { $_ } | Sort-Object -Unique)
        if ($srcs.Count -gt 1) {
            $problems += "$ds : the shared runs point to several different source seeds ($($srcs -join ', '))"
        }
    }
}

# --- conclusion -----------------------------------------------------------
Say ''
if ($problems.Count -eq 0) {
    Rule Green
    Say '  -Verify: all OK. Runs are consistent in configuration, code and counters.' Green
    Rule Green
    exit 0
}
Rule Red
Say "  -Verify: $($problems.Count) problem(s)" Red
$problems | ForEach-Object { Say "   - $_" Red }
Rule Red
exit 3
