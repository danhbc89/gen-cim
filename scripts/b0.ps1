<#
===============================================================================
  b0.ps1  --  run one arm of Gen-CIM on ONE dataset
===============================================================================

  Usage
  -----
      powershell -ExecutionPolicy Bypass -File scripts\b0.ps1 ca-grqc        # seeds 42,43,44
      powershell -ExecutionPolicy Bypass -File scripts\b0.ps1 ca-grqc 42     # a single run
      powershell -ExecutionPolicy Bypass -File scripts\b0.ps1 lastfm -DryRun # print the command only

  The budget k is fixed per dataset in $CFG below:
      email-eu-core k=10 | facebook k=20 | ca-grqc  k=20
      ca-hepth      k=20 | lastfm   k=50 | epinions k=50

  ARMS REPORTED IN THE PAPER
  --------------------------
  All five arms come from this one script; the switches select the arm.

      arm                   switches      results directory
      -------------------   -----------   ------------------------------------
      STD3_L0_topk          (defaults)    experiments/results_STD3_L0_topk
      STD3_L2_topk          -Loops 2      experiments/results_STD3_L2_topk
      STD3_L0_topk_nosc     -NoScoreNet   experiments/results_STD3_L0_topk_nosc
      STD3_L0_topk_p2only   -P2Only       experiments/results_STD3_L0_topk_p2only
      STD3_L0_topk_p3only   -P3Only       experiments/results_STD3_L0_topk_p3only

  Prerequisite: run scripts/run_baselines.py for the dataset FIRST.  Phase 2
  loads the UBG seed set from the baselines JSON, which train_gim.py looks up
  in --results_dir (train_gim.py:416).  Without it the preflight aborts rather
  than let UBG be recomputed on the fly.  Epinions is the exception: UBG does
  not terminate there, so $CFG sets ubg = $false for it.

  Output directories  ($tag = "L{loops}_{armTag}")
  ------------------------------------------------
      results / logs   ->  experiments/results_STD3_$tag , logs_STD3_$tag
      checkpoints      ->  experiments/ckpt_STD2_L{loops}[_nosc]

  The asymmetry is deliberate.  Sharing checkpoints across arms is what makes
  -Phase4Only meaningful, while results and logs must be split because the
  result file name gim_{ds}_k{k}_seed{s}.json carries no arm tag
  (train_gim.py:3080), so two arms sharing a directory would overwrite each
  other silently.

  Invariants checked against train_gim.py
  ---------------------------------------
  * :3681  checkpoints are namespaced per seed ({checkpoint_dir}/seed{seed}/),
           so the three seeds do not overwrite each other.
  * :416   the baselines JSON is looked up in --results_dir.
  * :443   --p2_extra_init ubg accepts only an entry whose length == k.
  * :327   --skip_p1 does NOT check that h_v exists; torch.load() then fails
           after the graph has already been loaded.
  * :1470-1537  under --inf_skip_swap the --inf_multi_* and
           --inf_perturb_restarts flags are inert.  --inf_extra_starts is not,
           and it affects the result.
  * :2039-2082  under --inf_skip_swap the final F is max(CEM best, the D_traj
           seeds from --inf_extra_starts), so changing --p4_decode need not
           change the final F.
  * :3012  the line *** HEADLINE NUMBER IS NOT FROM THE MODEL *** is printed
           when the winner is dtraj_direct_*.  Read it first in every arm.
  * :3149  arm_config.p4_cem_decode is written into the result JSON, so the
           arm can be identified from the result file itself.

  The script holds no queue and no state, and parses no logs.  Each invocation
  is an independent unit; if it dies, call it again (checkpoints already
  written are picked up by --resume).

  After the first run, read the log once by eye:
      - no [Skip P3] / [Skip P35] / [Skip P4]
      - the "Run budget" table appears, and the P1 line shows MC sims > 0
      - the [code] line shows src=<hash> rather than n/a
  From then on scripts/b0_collect.ps1 -Verify checks this on the JSON.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('ca-grqc', 'ca-hepth', 'email-eu-core', 'lastfm', 'facebook', 'epinions')]
    [string]   $Dataset,

    # [string[]] on purpose, not [int[]].  With `b0.ps1 ca-grqc 42,43`
    # PowerShell passes "42,43" as ONE string; [int[]] would culture-parse
    # it (comma = thousands separator) into @(4243) with no error, running
    # a single --seed 4243 instead of two runs.  Parsed by hand in $SeedList.
    [Parameter(Position = 1)]
    [string[]] $Seed = @('42', '43', '44'),

    [switch]   $DryRun,

    # Allow running without a valid baselines JSON.  UBG is then recomputed
    # on the fly at train_gim.py:499 with mc_runs = max(100, stage_a/2) = 250.
    # The default is to abort, so this never happens unintentionally.
    [switch]   $AllowUbgRecompute,

    # Reuse the Phase-1 representation h_v instead of retraining GATv2 for
    # every seed.  Phase 1 IS seed-dependent: train_gim.py:1816 seeds the
    # global RNG before run_phase1() at :1833, and run_phase1() takes no seed
    # of its own, so h_v(seed42) != h_v(seed43).  Sharing h_v therefore makes
    # the reported spread cover Phases 2-4 only.  The mode per (dataset,seed)
    # is recorded in B0_p1_manifest.csv: own = h_v already there for that
    # seed, shared = copied from another seed.
    # Trap: train_gim.py:327 is `if flag: return True`, so --skip_p1 does not
    # check whether h_v exists.  Passing it without the file makes
    # torch.load() fail after the graph is loaded.  This script passes the
    # flag only once it has put the file in place itself.
    [switch]   $SkipP1,

    # =======================================================================
    #  ARM SWITCHES.  None of these edit $COMMON; they go into a separate
    #  $ARM array that is appended AFTER it, so an arm value wins.
    # =======================================================================

    # Hephaestus loop count.  -1 = take it from $CFG.  [int] rather than
    # [switch] because both 0 and 2 are needed.
    [int]      $Loops = -1,

    # --no_resume: retrain every phase from scratch.  Exclusive with -SkipP1.
    [switch]   $Fresh,

    [ValidateSet('topk', 'cover', 'alloc')]
    [string]   $Decode = 'topk',

    [double]   $AllocLam = 1.0,

    [switch]   $Phase4Only,

    # This is why -UpToP3 carries --inf_dtraj_only: --skip_p4 on its own does
    # not stop _load_phase4_cem() from restoring a previous Phase-4 state.
    [switch]   $UpToP3,

    [switch]   $FeatCommunity,

    # The three ablation arms are pairwise exclusive (see $armAbort) -- run
    # them one at a time.
    [switch]   $P2Only,
    [switch]   $P3Only,
    [switch]   $NoScoreNet,

    [bool]     $AutoDecode    = $false,

    [switch]   $NoAutoDecode,

    [int]      $AutoDecodeN   = 2,

    [int]      $CemPatience   = 0,

    [double]   $CemPatienceTol = 0.0,

    [double]   $SigEnd        = 0,

    [string]   $BaselineSrc   = 'experiments/results',

    [string]   $Device        = 'cpu',

    [string]   $ResultsDir    = '',
    [string]   $CheckpointDir = '',
    [string]   $LogDir        = ''
)

$ErrorActionPreference = 'Continue'

# ---------------------------------------------------------------------------
#  SHARED CONFIGURATION -- single source of truth for every arm
# ---------------------------------------------------------------------------
#  One explicit set for all six real datasets and all ten LFR
#  configurations; nothing is left to a train_gim.py default, so the
#  command line in the log is a complete record of the run.
#  b0_collect.ps1 -Verify re-reads arm_config from each result JSON and
#  reports any run that drifted from this set.
$COMMON = @(
    '--p3_hidden', '512', '--p3_latent_dim', '256',
    '--p4_method', 'cem',
    '--p4_cem_pop', '60', '--p4_cem_iter', '25', '--p4_cem_mc', '500',
    # 0.2 == default (train_gim.py:243); kept explicit.
    '--p4_cem_elite', '0.2',
    # Phase 3.5 -> Phase 4.  sigma_start == sigma_end == 1.0 is deliberate:
    # a geometric ladder from x to x degenerates to a constant sigma for all
    # 60 steps, so the chain stays on the shell of radius R = 1.0*sqrt(d_z).
    # 1.0 is also a hard ceiling: ScoreNetConfig.sigma_max = 1.0
    # (score_net.py:258) and train_gim.py:1526-1531 never passes sigma_max.
    '--p4_langevin_schedule',    'ncsn',
    '--p4_langevin_sigma_start', '1.0',
    '--p4_langevin_sigma_end',   '1.0',
    # 0.2 == default (train_gim.py:3993); kept explicit.
    '--p4_langevin_ncsn_rate',   '0.2',
    # --p4_cem_sigma_scale is deliberately NOT set, so it stays 1.0
    # (train_gim.py:3713).  It multiplies sigma AFTER the Langevin chain
    # (rl_policy.py:1952-1953), i.e. after the reach line printed at :1925,
    # so a value above 1.0 would push sigma past sigma_max.
    # stage_c 500 differs from the default 200 (train_gim.py:3458).
    '--p2_mc_stage_a', '500', '--p2_mc_stage_c', '500',
    # --p2_perturb_threshold 0.85 == default (train_gim.py:356); explicit.
    '--p2_perturb_sampling', '--p2_perturb_top_k', '10',
    '--p2_perturb_r1_n', '15', '--p2_perturb_r2_n', '12', '--p2_perturb_r3_n', '5',
    '--p2_perturb_threshold', '0.85',
    '--p2_crossover', '--p2_crossover_pairs', '5', '--p2_crossover_n', '5',
    # score_epochs: one Adam step per epoch (score_net.py:390-405, no inner
    # loop).  The paper reports 20,000 epochs for Phase 3b.
    '--score_epochs', '20000', '--p35_out_gain', '1.0',
    '--eval_sims', '10000',
    # --inf_perturb_restarts and the --inf_multi_* flags are inert under
    # --inf_skip_swap (train_gim.py:1470-1537), so they are not declared.
    '--inf_skip_swap', '--inf_extra_starts', '15', '--inf_perturb_restarts', '0'
)

# ---------------------------------------------------------------------------
#  -P3Only must remove --inf_skip_swap from $COMMON
# ---------------------------------------------------------------------------
#  --inf_skip_swap is action="store_true" (train_gim.py:3996), so no later
#  flag can switch it off -- the only way is not to pass it.
#
#  Why that is required: under --inf_skip_swap inference takes the branch at
#  train_gim.py:2152, which never calls run_inference(), so the CVAE decoder
#  produces no candidate at all and the result falls back to D_traj or CEM --
#  exactly what this arm is meant to isolate.  Without the flag it takes the
#  full branch at :2198-2207 (run_inference -> CVAE sample), which is the
#  real measurement of the decoder.
#
#  The filter aborts if the token is gone, because otherwise it would
#  silently do nothing and -P3Only would measure D_traj while still being
#  labelled p3only.
#
#  Do NOT re-assign $COMMON here.  b0_LFR.ps1 extracts $COMMON from this
#  file by AST (Get-B0Common) and throws when it finds more than one
#  assignment to $COMMON (b0_LFR.ps1:338-343), which would break every
#  call of that script.  $COMMON stays a plain literal; what goes into
#  argv is $COMMON_EFF below.
$COMMON_EFF = @($COMMON)
if ($P3Only) {
    if ($COMMON -notcontains '--inf_skip_swap') {
        Write-Host ''
        Write-Host '  [ABORT] -P3Only: --inf_skip_swap not found in $COMMON.' `
                   -ForegroundColor Red
        Write-Host '          The filter here has become a no-op => the p3only arm would measure D_traj' `
                   -ForegroundColor Red
        Write-Host '          instead of the decoder, while still being labelled p3only.' `
                   -ForegroundColor Red
        Write-Host '          Check the $COMMON block again (around the --inf_extra_starts line).' `
                   -ForegroundColor Red
        exit 2
    }
    $_nBefore = $COMMON.Count
    $COMMON_EFF = @($COMMON | Where-Object { $_ -ne '--inf_skip_swap' })
    Write-Host ("  [COMMON] -P3Only: dropped --inf_skip_swap => $($COMMON_EFF.Count) elements " +
                "(was $_nBefore). The full inference branch (:2198) is enabled.") `
               -ForegroundColor DarkGray
}

function Remove-ArgPair {
    param([string[]] $Argv, [string[]] $Flags, [string[]] $BoolFlags = @())
    $out = New-Object System.Collections.Generic.List[string]
    for ($i = 0; $i -lt $Argv.Count; $i++) {
        $a = $Argv[$i]
        if ($BoolFlags -contains $a) { continue }
        if ($Flags -contains $a)     { $i++; continue }   # skip its value too
        $out.Add($a)
    }
    return $out.ToArray()
}

if ($SigEnd -gt 0) {
    if ($COMMON -notcontains '--p4_langevin_sigma_end') {
        Write-Host ''
        Write-Host '  [ABORT] -SigEnd: --p4_langevin_sigma_end not found in $COMMON.' `
                   -ForegroundColor Red
        Write-Host '          The filter becomes a no-op => the flag would appear TWICE in argv' `
                   -ForegroundColor Red
        Write-Host '          and the command line in the log would no longer show the real configuration.' `
                   -ForegroundColor Red
        exit 2
    }
    $_n0 = $COMMON_EFF.Count
    $COMMON_EFF = Remove-ArgPair $COMMON_EFF @('--p4_langevin_schedule',
                                               '--p4_langevin_sigma_start',
                                               '--p4_langevin_sigma_end',
                                               '--p4_langevin_ncsn_rate')
    Write-Host ("  [COMMON] -SigEnd: dropped the 4 Langevin flags of `$COMMON => " +
                "$($COMMON_EFF.Count) elements (was $_n0); `$ARM re-emits them.") `
               -ForegroundColor DarkGray
}

# -Phase4Only: drop the flags that --skip_p2 / --skip_p35 make inert.
# Keeping them would not change the result, but the logged command line
# would show --score_epochs next to --skip_p35 and a later reader could
# not tell whether ScoreNet was trained.  --p3_hidden / --p3_latent_dim
# are KEPT: they are needed to rebuild the CVAE/ScoreNet objects when the
# checkpoint is loaded, and dropping them gives a shape mismatch.
if ($Phase4Only) {
    $_n0 = $COMMON_EFF.Count
    $COMMON_EFF = Remove-ArgPair $COMMON_EFF `
        -Flags     @('--p2_mc_stage_a','--p2_mc_stage_c','--p2_perturb_top_k',
                     '--p2_perturb_r1_n','--p2_perturb_r2_n','--p2_perturb_r3_n',
                     '--p2_perturb_threshold','--p2_crossover_pairs',
                     '--p2_crossover_n','--score_epochs','--p35_out_gain') `
        -BoolFlags @('--p2_perturb_sampling','--p2_crossover')
    Write-Host ("  [COMMON] -Phase4Only: dropped $($_n0 - $COMMON_EFF.Count) P2/P3.5 elements " +
                "made inert by --skip_p2/--skip_p35 => $($COMMON_EFF.Count) elements.") `
               -ForegroundColor DarkGray
}

$CFG = @{
    'ca-grqc'       = @{ k = 20; loops = 0; ubg = $true;  r1 = 15; est_h = 1.4 }
    'ca-hepth'      = @{ k = 20; loops = 0; ubg = $true;  r1 = 15; est_h = 1.6 }
    'email-eu-core' = @{ k = 10; loops = 0; ubg = $true;  r1 = 20; est_h = 3.5 }
    'lastfm'        = @{ k = 50; loops = 0; ubg = $true;  r1 = 15; est_h = 4.1 }
    'facebook'      = @{ k = 20; loops = 0; ubg = $true;  r1 = 20; est_h = 16.9 }
    'epinions'      = @{ k = 50; loops = 0; ubg = $false; r1 = 15; est_h = 28.1 }
}

$c = $CFG[$Dataset]
$k = $c.k

#  Do NOT edit --p2_perturb_r1_n inside $COMMON (:674).  b0_LFR.ps1 pulls
#  $COMMON out by AST and aborts unless the array is a plain literal, so
#  overriding here is the only way to keep both scripts working.
$_i1 = [array]::IndexOf($COMMON_EFF, '--p2_perturb_r1_n')
if ($_i1 -ge 0 -and "$($c.r1)" -ne $COMMON_EFF[$_i1 + 1]) {
    $_r1Old = $COMMON_EFF[$_i1 + 1]
    $COMMON_EFF[$_i1 + 1] = "$($c.r1)"
    Write-Host ("  [COMMON] $Dataset : --p2_perturb_r1_n $_r1Old -> $($c.r1)") `
               -ForegroundColor DarkGray
}

# PowerShell parameter names are case-insensitive, so `$loops = $c.loops`
# here would overwrite the $Loops parameter itself.
$nLoops = $c.loops

$SeedList = @()
foreach ($tok in $Seed) {
    foreach ($piece in ($tok -split '[,;\s]+')) {
        if ($piece -eq '') { continue }
        if ($piece -notmatch '^[0-9]+$') {
            Write-Host "[ABORT] seed is not an integer: '$piece' (from '$tok')" -ForegroundColor Red
            exit 2
        }
        $v = [int]$piece
        if ($v -gt 9999) {
            Write-Host "[ABORT] seed = $v is too large -- almost certainly a comma-joining mistake." -ForegroundColor Red
            Write-Host "        Retype it as:  scripts\b0.ps1 $Dataset 42,43,44" -ForegroundColor Red
            exit 2
        }
        if ($SeedList -notcontains $v) { $SeedList += $v }
    }
}
if ($SeedList.Count -eq 0) {
    Write-Host "[ABORT] no valid seed" -ForegroundColor Red
    exit 2
}
$Seed = $null   # from here on use $SeedList only

function Say([string]$m, [string]$col = 'Gray') { Write-Host $m -ForegroundColor $col }
function Rule([string]$col = 'Cyan') { Write-Host ('=' * 78) -ForegroundColor $col }
function Bang([string]$col = 'Red')  { Write-Host ('!' * 78) -ForegroundColor $col }

# ---------------------------------------------------------------------------
#  -NoAutoDecode -> $AutoDecode = $false
# ---------------------------------------------------------------------------
#  Must sit HERE: before $armTag, before $ARM and before the $armAbort
#  block, since everything downstream reads $AutoDecode.
if ($NoAutoDecode) {
    if ($PSBoundParameters.ContainsKey('AutoDecode') -and $AutoDecode) {
        Say ''
        Say '  [ABORT] -NoAutoDecode together with -AutoDecode $true: contradictory.' Red
        Say '          Pass only one of the two.' Red
        exit 2
    }
    $AutoDecode = $false
}

# ---------------------------------------------------------------------------
#  -AutoDecode under -P2Only / -P3Only
# ---------------------------------------------------------------------------
#  Both arms carry --skip_p4, so the decode gate has nothing to act on and
#  is switched off automatically rather than aborting.
if ($P2Only -or $P3Only) {
    $_armName = if ($P2Only) { '-P2Only' } else { '-P3Only' }
    if ($PSBoundParameters.ContainsKey('AutoDecode')) {
        if ($AutoDecode) {
            Say ''
            Say "  [ABORT] -AutoDecode `$true passed by hand together with $_armName" Red
            Say ("   - $_armName carries --skip_p4 => the decode gate has no effect, " +
                 "but it still costs 2*(1+$AutoDecodeN)=$((1+$AutoDecodeN)*2) evals " +
                 "at --eval_sims 10000 and then discards the result.") Red
            Say '   - Drop -AutoDecode (the script switches it off itself), or drop the arm.' Red
            exit 2
        }
    } elseif ($AutoDecode) {
        $AutoDecode = $false
        Say ("  [AUTO] $_armName => -AutoDecode switched off automatically. The gate needs Phase 4 to " +
             "mean anything; keeping it would only waste $((1+$AutoDecodeN)*2) evals. " +
             "`$armTag will be '$Decode'.") Yellow
    }
}

# ===========================================================================
#  ARM:  loops override / decode / fresh / phase-4-only
# ===========================================================================
# --- (a) loops override -----------------------------------------------------

if ($Loops -ge 0) {
    if ($Loops -ne $c.loops) {
        Say ''
        Bang
        Say "  -Loops $Loops OVERRIDES the configuration of $Dataset (CFG: n_loops=$($c.loops))" Red
        Say "  STD2: n_loops=0 for ALL 6 datasets -- that is the uniform set of Table 3." Red
        Say "  Table 5 (ca-hepth & facebook n_loops=2) is done SEPARATELY, after" Red
        Say "  Table 3 has finished => -Loops 2 is the right way to do that." Red
        Say "  => This run goes in its own directory (tag L$Loops) and must NOT be mixed" Red
        Say "     into the Table 3 directory." Red
        Bang
        Say ''
    }
    $nLoops = $Loops
}

# --- (b) arm tag -> directory names -----------------------------------------
#  The result JSON carries no arm tag, so the tag has to live in the
#  directory name; otherwise two arms overwrite each other in silence.
$lamStr = $AllocLam.ToString([System.Globalization.CultureInfo]::InvariantCulture)
if ($Decode -eq 'alloc') {
    $armTag = 'alloc' + ($lamStr -replace '\.', 'p')
} else {
    $armTag = $Decode
}
if ($UpToP3) { $armTag = 'lamprobe' }
if ($AutoDecode) { $armTag = 'auto' }
if ($CemPatience -gt 0) { $armTag = "${armTag}_pat${CemPatience}" }
if ($FeatCommunity) { $armTag = "${armTag}_featc" }
if ($P2Only)     { $armTag = "${armTag}_p2only" }
if ($P3Only)     { $armTag = "${armTag}_p3only" }
if ($NoScoreNet) { $armTag = "${armTag}_nosc" }
if ($SigEnd -gt 0) { $armTag = "${armTag}_ncsn$([int]($SigEnd * 100))" }
$tag = "L${nLoops}_${armTag}"

#  Checkpoints are shared between arms (that is what -Phase4Only relies on),
#  but cem_result_{ds}.pt has no arm tag either (train_gim.py:494), so a
#  second arm overwrites the .pt of the first.  The JSON stays safe.
if ($ResultsDir    -eq '') { $ResultsDir    = "experiments/results_STD3_$tag" }
if ($CheckpointDir -eq '') {
    $CheckpointDir = "experiments/ckpt_STD2_L${nLoops}" +
                     $(if ($FeatCommunity) { '_featc' } else { '' }) +
                     $(if ($NoScoreNet)    { '_nosc'  } else { '' })
}
if ($LogDir        -eq '') { $LogDir        = "logs_STD3_$tag" }

# --- (c) $ARM ---------------------------------------------------------------
$ARM = @('--p4_decode', $Decode)
if ($Decode -eq 'alloc') { $ARM += @('--p4_alloc_lam', $lamStr) }
if ($Fresh)              { $ARM += '--no_resume' }
if ($SigEnd -gt 0) {
    if ($SigEnd -lt 0.2) {
        Write-Host ''
        Write-Host "  [ABORT] -SigEnd $SigEnd < 0.2 cannot be used with ncsn." -ForegroundColor Red
        Write-Host '          ncsn + small sigma_end => the chain COLLAPSES (train_gim.py:4052-4058):' -ForegroundColor Red
        Write-Host '          28/60 steps lie below sigma=0.2 and the step size shrinks to 0.2*0.05^2 = 5e-4.' -ForegroundColor Red
        Write-Host '          Measured: reach 6.2508 -> 4.6192.' -ForegroundColor Red
        Write-Host '          Safe values: 0.2 (R=3.2) / 0.5 (R=8) / 1.0 (R=16).' -ForegroundColor Red
        Write-Host '          For the narrow legacy configuration, DROP -SigEnd altogether (const + 0.05).' -ForegroundColor Red
        exit 2
    }
    if ($SigEnd -gt 1.0) {
        Write-Host ''
        Write-Host "  [ABORT] -SigEnd $($SigEnd) > sigma_max = 1.0." -ForegroundColor Red
        Write-Host '          ScoreNetConfig.sigma_max = 1.0 (score_net.py:258) and' -ForegroundColor Red
        Write-Host '          train_gim.py:1526-1531 does NOT pass sigma_max (there is no CLI flag),' -ForegroundColor Red
        Write-Host '          so the network has NEVER seen sigma > 1.0.  Sampling there is extrapolation,' -ForegroundColor Red
        Write-Host '          not the score field => the measured numbers could not be defended.' -ForegroundColor Red
        Write-Host '          The hard ceiling of R is 1.0*sqrt(256) = 16.' -ForegroundColor Red
        exit 2
    }
    if ($SigEnd -eq 1.0) {
        Write-Host ''
        Write-Host '  [NOTE] -SigEnd 1.0 COINCIDES with the new default of $COMMON (ncsn, constant sigma 1.0).' `
                   -ForegroundColor Yellow
        Write-Host '          the resulting argv is IDENTICAL to a normal run, only the directory differs (_ncsn100).' `
                   -ForegroundColor Yellow
        Write-Host '          For the default configuration, DROP -SigEnd altogether; use -SigEnd only for' `
                   -ForegroundColor Yellow
        Write-Host '          values OTHER than 1.0 (0.2 -> R=3.2 ; 0.5 -> R=8).' -ForegroundColor Yellow
    }
    $ARM += @('--p4_langevin_schedule',    'ncsn',
              '--p4_langevin_sigma_start', ("{0:0.0###}" -f $SigEnd),
              '--p4_langevin_sigma_end',   ("{0:0.0###}" -f $SigEnd),
              '--p4_langevin_ncsn_rate',   '0.2')
    Write-Host ("  [P3.5->P4] ncsn, CONSTANT sigma = $SigEnd  =>  R = " +
                ("{0:0.##}" -f ($SigEnd * [math]::Sqrt(256))) +
                "   (overrides the constant sigma 1.0 of `$COMMON)") -ForegroundColor Cyan
}
if ($Phase4Only)         { $ARM += @('--skip_p1', '--skip_p2', '--skip_p3', '--skip_p35') }
if ($UpToP3)             { $ARM += @('--skip_p4', '--inf_dtraj_only') }
if ($FeatCommunity)      { $ARM += '--p1_feat_community' }
# Declaration order does not matter to argparse, but $ARM is appended AFTER
# $COMMON, so a value repeated here wins: argparse keeps the last
# occurrence.
if ($P2Only)     { $ARM += @('--skip_p3', '--skip_p35', '--skip_p4', '--inf_dtraj_only') }
if ($NoScoreNet) { $ARM += @('--no_score') }
if ($P3Only)     { $ARM += @('--skip_p4', '--inf_dtraj_only', '--inf_no_polish',
                             '--no_score', '--inf_extra_starts', '0') }
if ($AutoDecode) {
    $ARM += @('--p4_decode_auto', '--p3a_cover_decode_n', "$AutoDecodeN")
}
if ($CemPatience -gt 0) {
    $ARM += @('--p4_cem_patience', "$CemPatience",
              '--p4_cem_patience_tol', ("{0:0.####}" -f $CemPatienceTol))
}

# --- (d) switch combinations that cannot be used together -------------------
$armAbort = @()
if ($UpToP3 -and $Phase4Only) {
    $armAbort += ("-UpToP3 and -Phase4Only are mutually exclusive: one skips Phase 4 " +
                  "(--skip_p4), the other skips Phase 1-3.5 to run ONLY Phase 4. " +
                  "Together they skip everything and the run trains nothing.")
}
if ($UpToP3 -and $Decode -eq 'alloc') {
    $armAbort += ("-UpToP3 with -Decode alloc: Phase 4 is skipped by --skip_p4, so " +
                  "lam is NOT read, yet the arm tag/directory still carries 'alloc" +
                  "$lamStr' => the log and directory name describe a configuration that did not " +
                  "run. -UpToP3 is the lam PROBING step; drop -Decode (default " +
                  "topk), measure lam, then use -Decode alloc -AllocLam <lam*> " +
                  "-Phase4Only in step (3).")
}
if ($AutoDecode -and $Decode -eq 'alloc') {
    $armAbort += ("-AutoDecode with -Decode alloc: the gate only ranks topk vs " +
                  "cover, so it would OVERWRITE 'alloc' and lam=$lamStr would be dropped " +
                  "silently. AutoDecode DEFAULTS to `$false, so this block only fires " +
                  "when you HAVE passed -AutoDecode `$true by hand: drop it (or drop " +
                  "-Decode alloc). Passing -NoAutoDecode also works but is redundant.")
}
if ($AutoDecode -and $UpToP3) {
    $armAbort += ("-AutoDecode with -UpToP3: the gate runs before the Phase 4 skip " +
                  "check, so it still costs 2*(1+$AutoDecodeN) evals at T=10000 " +
                  "to pick a rule, and then --skip_p4 drops Phase 4 => that rule is NOT " +
                  "used. AutoDecode DEFAULTS to `$false, so this block only " +
                  "fires when you HAVE passed -AutoDecode `$true by hand: drop it (the log still " +
                  "prints the [P3a cover-decode] table if --p3a_cover_decode is added).")
}
if ($CemPatienceTol -ne 0.0 -and $CemPatience -le 0) {
    $armAbort += ("-CemPatienceTol $CemPatienceTol with -CemPatience 0: tol is only " +
                  "read when patience > 0, so this value is IGNORED silently and " +
                  "CEM still runs the full --p4_cem_iter. Add -CemPatience <P> or drop " +
                  "-CemPatienceTol.")
}
if ($CemPatienceTol -lt 0.0) {
    $armAbort += ("-CemPatienceTol $CemPatienceTol < 0: the condition is " +
                  "(best_F increase > tol), so a negative tol makes even a decrease " +
                  "count as an increase => the stall counter never runs, early stop " +
                  "NEVER fires, while the log still prints 'early stop armed'. " +
                  "Use 0.0 (any positive increase resets) or a positive number " +
                  "taken from 2*sem at the same --p4_cem_mc.")
}
if ($CemPatience -gt 0 -and $UpToP3) {
    $armAbort += ("-CemPatience with -UpToP3: Phase 4 is skipped by --skip_p4, so " +
                  "CEM never runs and patience is ignored silently. Drop " +
                  "-CemPatience in step (1).")
}

# -- the three ablation arms are mutually exclusive (kept in sync with b0_LFR.ps1)
if ($P2Only -and $P3Only) {
    $armAbort += ("-P2Only with -P3Only: these two arms sit at opposite ends of the same " +
                  "axis (Phase 2 floor vs Phase 3 decoder). Run them one at a time.")
}
if ($P2Only -and $NoScoreNet) {
    $armAbort += ("-P2Only with -NoScoreNet: -P2Only already carries --skip_p35, so " +
                  "ScoreNet is NOT trained anyway. Adding --no_score does not change " +
                  "a single bit; it only makes the arm tag falsely suggest two different arms.")
}
if ($P3Only -and $NoScoreNet) {
    $armAbort += ("-P3Only with -NoScoreNet: -P3Only ALREADY carries --no_score (see " +
                  "the comment in the param block). Redundant.")
}
if ($CemPatience -gt 0 -and ($P2Only -or $P3Only)) {
    $armAbort += ("-CemPatience $CemPatience with -P2Only/-P3Only: both of those arms " +
                  "carry --skip_p4, so CEM does not run => patience is IGNORED silently.")
}
if ($UpToP3 -and ($P2Only -or $P3Only -or $NoScoreNet)) {
    $armAbort += ("-UpToP3 with -P2Only/-P3Only/-NoScoreNet: -UpToP3 is step (1) " +
                  "of the lam* MEASUREMENT procedure (it writes checkpoints for funded_spread.py), " +
                  "not an ablation arm. Run it separately.")
}
if ($Phase4Only -and ($P2Only -or $P3Only)) {
    $armAbort += ("-Phase4Only with -P2Only/-P3Only: -Phase4Only skips Phase 1-3.5 " +
                  "to run ONLY Phase 4, while those two arms both carry --skip_p4 => " +
                  "combined, NO phase runs, and the run still prints an F read from " +
                  "an old checkpoint. Mutually exclusive.")
}
if ($Fresh -and $SkipP1) {
    $armAbort += ("-Fresh and -SkipP1 are mutually exclusive: -Fresh means retrain " +
                  "from scratch, -SkipP1 means load an existing h_v.")
}
if ($Fresh -and $Phase4Only) {
    $armAbort += ("-Fresh and -Phase4Only are mutually exclusive: --no_resume --skip_p1 " +
                  "--skip_p2 --skip_p3 --skip_p35 only reruns Phase 4, which is " +
                  "exactly what -Phase4Only does already; adding -Fresh only creates the illusion that " +
                  "phases 1-3 are retrained.")
}
if ($SkipP1 -and $Phase4Only) {
    $armAbort += "-Phase4Only already includes --skip_p1; -SkipP1 is superfluous."
}
if ($AllocLam -ne 1.0 -and $Decode -ne 'alloc') {
    $armAbort += ("-AllocLam $lamStr has no effect with -Decode ${Decode}: " +
                  "lam is only read by decode='alloc'. The script will NOT " +
                  "pass --p4_alloc_lam, so unless it is blocked here this flag " +
                  "would be ignored silently. Either add -Decode alloc or drop -AllocLam.")
}
if ($armAbort.Count -gt 0) {
    Say ''
    Say '[ABORT] invalid flag combination -- nothing was run:' Red
    $armAbort | ForEach-Object { Say "   - $_" Red }
    exit 2
}

$decodeDesc = "decode=$Decode"
if ($Decode -eq 'alloc') { $decodeDesc = "decode=alloc, lam=$lamStr" }

Say ''
Rule
Say "  B0  $Dataset  k=$k  n_loops=$nLoops  ubg=$($c.ubg)  r1=$($c.r1)  seeds=$($SeedList -join ',')" Cyan
Say "      arm      = $tag   ($decodeDesc)" Cyan
Say "      fresh    = $([bool]$Fresh)   phase4_only = $([bool]$Phase4Only)   skip_p1 = $([bool]$SkipP1)" Cyan
Say "      results  = $ResultsDir" DarkGray
Say "      ckpt     = $CheckpointDir" DarkGray
Say "      logs     = $LogDir" DarkGray
Rule

# ===========================================================================
#  PREFLIGHT -- runs once for this dataset, before any time is spent
# ===========================================================================
$abort = @()

if (-not (Test-Path 'scripts/train_gim.py')) {
    $abort += "scripts/train_gim.py not found -- run the script from the repo root (e.g. D:\IM_AI)"
}

foreach ($f in @('utils/run_counters.py', 'utils/evaluation.py',
                 'diffusion/ic_model.py', 'models/value_net.py')) {
    if (-not (Test-Path $f)) {
        $abort += "missing $f"
        continue
    }
    if ($f -eq 'utils/run_counters.py') { continue }
    if (-not (Get-Content $f -Raw).Contains('run_counters')) {
        $abort += "$f does not reference run_counters => this copy is NOT instrumented; the budget would be silently under-counted"
    }
}
if ((Test-Path 'utils/run_counters.py') -and
    -not (Get-Content 'utils/run_counters.py' -Raw).Contains('def code_version')) {
    $abort += "utils/run_counters.py lacks code_version() => the new version was not copied (provenance would be null)"
}

$blSkipWhy = ''
if (-not $c.ubg) {
    $blSkipWhy = "$Dataset does not use ubg"
} elseif ($BaselineSrc -eq '') {
    $blSkipWhy = '-BaselineSrc is empty'
} elseif (-not (Test-Path $BaselineSrc)) {
    $blSkipWhy = "-BaselineSrc '$BaselineSrc' does not exist"
} else {
    $blSrcFull = (Resolve-Path $BaselineSrc).Path
    $blDstFull = ''
    if (Test-Path $ResultsDir) { $blDstFull = (Resolve-Path $ResultsDir).Path }
    if ($blSrcFull -eq $blDstFull) {
        $blSkipWhy = 'BaselineSrc and ResultsDir are the same directory'
    }
}

$ubgScanDir = $ResultsDir

if ($blSkipWhy -ne '') {
    Say "  [bl] not copying baselines: $blSkipWhy" DarkGray
} else {
    if (-not $DryRun -and -not (Test-Path $ResultsDir)) {
        New-Item $ResultsDir -ItemType Directory -Force | Out-Null
    }
    $nCp = 0
    $blSeen = @{}
    foreach ($pat in @("baselines_${Dataset}_k${k}_*seed42.json",
                       "baselines_${Dataset}_k${k}_seed42.json",
                       "baselines_${Dataset}_k${k}.json")) {
        foreach ($bsrc in (Get-ChildItem -Path $BaselineSrc -Filter $pat `
                                         -ErrorAction SilentlyContinue)) {
            if ($blSeen.ContainsKey($bsrc.Name)) { continue }
            $blSeen[$bsrc.Name] = $true
            $bdst = Join-Path $ResultsDir $bsrc.Name
            if (Test-Path $bdst) { continue }
            $nCp++
            if ($DryRun) {
                Say "  [bl] DryRun: WOULD copy $($bsrc.Name)  $BaselineSrc -> $ResultsDir" Yellow
            } else {
                Copy-Item $bsrc.FullName $bdst -Force
                Say "  [bl] copy $($bsrc.Name)  $BaselineSrc -> $ResultsDir" Green
            }
        }
    }
    if ($nCp -eq 0) {
        Say ("  [bl] nothing copied from $BaselineSrc (already there, or no " +
             "baselines_${Dataset}_k${k}* file exists there)") DarkGray
    }
    if ($DryRun -and $nCp -gt 0) { $ubgScanDir = $BaselineSrc }
}

# (2) UBG.  train_gim.py:418 globs the baselines JSON inside results_dir, so
#     pointing --results_dir somewhere new without copying that file makes
#     the lookup fail silently and UBG be recomputed on the fly.  This
#     check aborts first.
$ubgWillRecompute = $null   # $null = not applicable; string = why UBG would be recomputed

if ($c.ubg) {
    $cands = @()
    foreach ($pat in @("baselines_${Dataset}_k${k}_*_seed42.json",
                       "baselines_${Dataset}_k${k}_seed42.json")) {
        $cands += Get-ChildItem -Path $ubgScanDir -Filter $pat -ErrorAction SilentlyContinue
    }
    $cands += Get-ChildItem -Path $ubgScanDir -Filter "baselines_${Dataset}_k${k}.json" `
                            -ErrorAction SilentlyContinue
    $cands = $cands | Sort-Object FullName -Unique | Sort-Object LastWriteTime -Descending

    if ($cands.Count -eq 0) {
        $ubgWillRecompute = "no baselines_${Dataset}_k${k}_*seed42.json file in $ubgScanDir"
    } else {
        $hitFile = $null
        $bad     = @()
        foreach ($bf in $cands) {
            $okUbg = $false
            try {
                $j = Get-Content $bf.FullName -Raw | ConvertFrom-Json
                foreach ($p in $j.baselines.PSObject.Properties) {
                    if ($p.Name -notmatch '(?i)ubg') { continue }
                    if ($null -ne $p.Value.seeds -and @($p.Value.seeds).Count -eq $k) { $okUbg = $true }
                }
            } catch {
                $bad += "$($bf.Name): corrupt JSON -- $($_.Exception.Message)"
                continue
            }
            if ($okUbg) { $hitFile = $bf; break }
            $bad += "$($bf.Name): readable but has no ubg.seeds entry of length $k"
        }

        foreach ($b in $bad) { Say "  [!!] $b" Yellow }

        if ($hitFile) {
            Say "  [ok] ubg  $($hitFile.Name)  (ubg.seeds of length $k)" Green
            if ($bad.Count -gt 0) {
                Say ("       (train_gim.py goes through every candidate, so " +
                     "the $($bad.Count) faulty file(s) above do not block it)") DarkGray
            }
        } else {
            $ubgWillRecompute = "$($cands.Count) baselines file(s) exist but none is usable (see [!!] above)"
        }
    }
} else {
    Say "  [--] $Dataset does not use ubg (UBG = OOT) -- skipping the baselines check" DarkGray
}

if ($ubgWillRecompute) {
    $mcRe = [Math]::Max(100, [int](500 / 2))   # p2_mc_stage_a = 500 in $COMMON
    if ($AllowUbgRecompute) {
        Say ''
        Say '  [WARNING] UBG WILL BE RECOMPUTED ON THE FLY' Yellow
        Say "             reason: $ubgWillRecompute" Yellow
        Say "             where : train_gim.py:499  UBG(mc_runs=$mcRe, seed=eval_seed=42)" Yellow
        Say "             cost  : included in P2 of the 'Run budget' table -- NOT" Yellow
        Say "                      the Table 4 number (Table 4 is UBG run separately with a larger mc)." Yellow
        Say "             seed set: computed by train_gim itself, DIFFERENT from the seed set of" Yellow
        Say "                      run_baselines.py => must be stated explicitly in the M1 reply." Yellow
        Say "             -AllowUbgRecompute was passed by hand => continuing." Yellow
    } else {
        $abort += ("UBG would be recomputed on the fly: $ubgWillRecompute. " +
                   "Silent recomputation is exactly what broke Table 3 last time. " +
                   "Either (a) point -BaselineSrc at a directory that ALREADY has the baselines file " +
                   "(default 'experiments/results'; the script copies it into " +
                   "$ResultsDir); or (b) create the baselines file first: " +
                   "python scripts/run_baselines.py " +
                   "--dataset $Dataset --k $k --methods ubg --seed 42 ; " +
                   "or (c) accept the recomputation (mc_runs=$mcRe) by adding -AllowUbgRecompute.")
    }
}

if ($Phase4Only) {
    $needP4 = @("h_v_${Dataset}.pt", "h_G_${Dataset}.pt", "v_phi_${Dataset}.pt",
                "d_traj_${Dataset}.pkl", "mc_cache_${Dataset}.pkl",
                "cvae_${Dataset}.pt", "score_net_${Dataset}.pt")
    if ($NoScoreNet) {
        $needP4 = @($needP4 | Where-Object { $_ -ne "score_net_${Dataset}.pt" })
    }
    foreach ($s in $SeedList) {
        $sd      = Join-Path $CheckpointDir "seed$s"
        $missing = @()
        foreach ($nf in $needP4) {
            if (-not (Test-Path (Join-Path $sd $nf))) { $missing += $nf }
        }
        if ($missing.Count -gt 0) {
            $abort += ("-Phase4Only but seed $s is missing $($missing.Count)/" +
                       "$($needP4.Count) checkpoints in ${sd}: " +
                       ($missing -join ', ') +
                       ".  Run stage 1 first: powershell -File scripts\b0.ps1 " +
                       "$Dataset $($SeedList -join ',') -Fresh -Loops $nLoops")
        }
    }
}

if ($NoScoreNet) {
    $leakNames = @("rl_policy_${Dataset}.pt", "cem_result_${Dataset}.pt")
    foreach ($s in $SeedList) {
        $sd    = Join-Path $CheckpointDir "seed$s"
        $leaks = @()
        foreach ($nf in $leakNames) {
            if (Test-Path (Join-Path $sd $nf)) { $leaks += $nf }
        }
        if ($leaks.Count -gt 0) {
            $abort += ("-NoScoreNet but ${sd} already has " + ($leaks -join ', ') +
                       " => _p4_skip (train_gim.py:2946-2949, resume is ON by " +
                       "default) makes PHASE 4 SKIP ITSELF and the run would report the old CEM " +
                       "under the _nosc label. Delete those two files in ${sd} (or " +
                       "add -Fresh to retrain from scratch).")
        }
    }
    if (-not $Phase4Only) {
        $needPre = @("h_v_${Dataset}.pt", "h_G_${Dataset}.pt", "v_phi_${Dataset}.pt",
                     "d_traj_${Dataset}.pkl", "mc_cache_${Dataset}.pkl",
                     "cvae_${Dataset}.pt")
        $baseDir = "experiments/ckpt_STD2_L${nLoops}" +
                   $(if ($FeatCommunity) { '_featc' } else { '' })
        foreach ($s in $SeedList) {
            $sd = Join-Path $CheckpointDir "seed$s"
            $miss = @($needPre | Where-Object { -not (Test-Path (Join-Path $sd $_)) })
            if ($miss.Count -eq 0) { continue }
            Say ''
            Say ("  [WARNING] -NoScoreNet: seed $s is missing $($miss.Count)/" +
                 "$($needPre.Count) P1-P3 checkpoints in $sd") Yellow
            Say '             => this arm would RETRAIN P1/P2/P3 from scratch (many hours).' Yellow
            Say '             To measure ScoreNet alone, copy from the FULL branch:' Yellow
            Say ("               `$src = '$baseDir/seed$s'; `$dst = '$sd'") Gray
            Say '               New-Item $dst -ItemType Directory -Force | Out-Null' Gray
            Say ("               @('" + ($needPre -join "','") +
                 "') | % { Copy-Item (Join-Path `$src `$_) `$dst }") Gray
            Say '             THEN RE-RUN. Do NOT copy rl_policy/cem_result/score_net:' Yellow
            Say '             the first two make Phase 4 skip itself (see the guard above).' Yellow
            Say ("             After copying, the cheapest route is: -Phase4Only -NoScoreNet") Yellow
        }
    }
}

#  (6) A stale rl_policy / cem_result left in the checkpoint directory makes
#      Phase 4 skip itself and report the numbers of the OLD configuration
#      under the new directory name.
if (-not $Fresh) {
    foreach ($s in $SeedList) {
        $sd    = Join-Path $CheckpointDir "seed$s"
        $leaks = @(@("rl_policy_${Dataset}.pt", "cem_result_${Dataset}.pt") |
                   Where-Object { Test-Path (Join-Path $sd $_) })
        if ($leaks.Count -eq 0) { continue }
        $_why = if ($SigEnd -gt 0) { "-SigEnd $($SigEnd)" }
                else { 'default Phase 4 configuration (ncsn, constant sigma 1.0)' }
        $abort += ("$_why but ${sd} already has " + ($leaks -join ', ') +
                   " => _p4_skip (train_gim.py:3075-3076, resume ON by default) " +
                   "makes PHASE 4 SKIP ITSELF.  Those files were produced by the OLD configuration " +
                   "(const + sigma_end 0.05 + sigma_scale 1.7), so this run would " +
                   "report exactly the OLD number under the new label, with a dF = 0 that is " +
                   "FAKE.  Move those two files aside to keep them as a control " +
                   "(P1..P3.5 are NOT touched and are still reused):")
        $abort += ("    `$d = '$sd'" +
                   "; Get-ChildItem `$d -Filter 'rl_policy_${Dataset}*.pt'" +
                   " | Rename-Item -NewName { `$_.Name + '.bak_ctrl' }" +
                   "; Get-ChildItem `$d -Filter 'cem_result_${Dataset}*.pt'" +
                   " | Rename-Item -NewName { `$_.Name + '.bak_ctrl' }")
        $abort += ("    (or add -Fresh, but -Fresh retrains ALL of P1..P3.5 " +
                   "~50h, which this change does not touch)")
    }
}

if ($abort.Count -gt 0) {
    Say ''
    Say '[ABORT] Preflight failed -- nothing was run:' Red
    $abort | ForEach-Object { Say "   - $_" Red }
    exit 1
}

if (Test-Path '.git') {
    Say "  [ok] .git present" Green
} else {
    Say "  [--] no .git -- provenance relies on the SHA-256 fingerprint (code_version.source)" DarkGray
}

# ---------------------------------------------------------------------------
#  (3) Warnings for decode != topk.  Not blocking -- the five arms in the
#      paper all use topk, so this only matters for exploratory runs.
# ---------------------------------------------------------------------------
if ($Decode -ne 'topk') {

    Say ''
    Say '  [WARNING] decode only changes the CEM path, and may NOT change the final F' Yellow
    Say "             `$COMMON has --inf_skip_swap --inf_extra_starts 15 =>" Yellow
    Say "             final F = max(CEM best, 15 D_traj seeds) (train_gim.py:2063)." Yellow
    Say "             On email, the published number comes from dtraj_direct_7 with" Yellow
    Say "             CEM best 40.33 vs final 40.6517 => CEM contributes 0." Yellow
    Say "             => you MUST read the 'CEM best_F' line and the block" Yellow
    Say "                '*** HEADLINE NUMBER IS NOT FROM THE MODEL ***'" Yellow
    Say "                (train_gim.py:3012-3020). If that block appears," Yellow
    Say "                the final F is NOT evidence for this decode." Yellow

    if ($Decode -eq 'alloc' -and $AllocLam -ne 0.0) {
        $fsPat  = "funded_spread_${Dataset}_k${k}_dz256_*.json"
        $fsHits = @(Get-ChildItem -Path '.' -Filter $fsPat -Recurse `
                                  -ErrorAction SilentlyContinue)
        Say ''
        if ($fsHits.Count -eq 0) {
            Bang Yellow
            Say "  lam=$lamStr has NOT BEEN MEASURED on $Dataset (k=$k) at d_z=256" Yellow
            Say "  The only evidence for lam=1 is email-eu-core k=10 alpha=0.50" Yellow
            Say "  d_z=32 (+0.4801 at T=10000, 21x sem_lb), free region" Yellow
            Say "  {0.1, 0.5, 1.0} and it BREAKS at 1.5.  STD2 uses d_z=256 => NO single" Yellow
            Say "  dataset, email included, has a measurement matching this configuration." Yellow
            Say "  If lam falls OUTSIDE the free region then funded_min < L_k, i.e. alloc" Yellow
            Say "  falls BELOW the cover floor: the number would be bad BECAUSE OF A WRONG LAM, not because alloc is wrong," Yellow
            Say "  and the two causes cannot be separated from the result." Yellow
            Say '' Yellow
            Say "  Measure it first with (once checkpoint $CheckpointDir/seed42 exists):" Yellow
            Say ("    python -u scripts/funded_spread.py --dataset $Dataset " +
                 "--k $k --checkpoint_dir $CheckpointDir/seed42 " +
                 "--base_n 20 --lam $lamStr") Cyan
            Say "  Accept this lam only if funded_min == L_k." Yellow
            Bang Yellow
        } else {
            Say ("  [ok] found $($fsHits.Count) funded_spread_*dz256* file(s) for " +
                 "$Dataset -- check funded_min == L_k at lam=$lamStr yourself") Green
            $fsHits | Select-Object -First 5 |
                ForEach-Object { Say "       $($_.FullName)" DarkGray }
        }
    }

    if ($Phase4Only) {
        Say ''
        Say ("  [note] cem_result_${Dataset}.pt (train_gim.py:494) has NO arm " +
             "tag.") DarkGray
        Say ("          This arm will overwrite the .pt of the previous arm in " +
             "$CheckpointDir/seed*/.") DarkGray
        Say ("          The result JSON is safe (separate results_dir). To " +
             "keep both .pt") DarkGray
        Say ("          files, copy the checkpoint directory aside before running the " +
             "second arm.") DarkGray
    }
    Say ''
}

# ---------------------------------------------------------------------------
#  (5) -Fresh with several seeds recomputes Phase 1 for each seed.
#      Not blocked: Resolve-P1 returns computed whenever -SkipP1 is absent,
#      and -Fresh cannot be combined with -SkipP1 (abort above), so under
#      -Fresh every seed gets its own h_v.
# ---------------------------------------------------------------------------
if ($Fresh -and $SeedList.Count -gt 1) {
    Say ''
    Say "  [WARNING] -Fresh with $($SeedList.Count) seeds => P1 recomputed SEPARATELY for each seed" Yellow
    Say "             (Resolve-P1 shares h_v only with -SkipP1, and -Fresh blocks -SkipP1)." Yellow
    Say "             The PUBLISHED runs shared h_v: 'Ablation 42 43 44\facebook.txt'" Yellow
    Say "             reports 'P1 (GNN embed) 4286.9s', identical to 0.1s across all 3 seeds." Yellow
    Say "             => the std of this arm includes P1 variance, the Table 3 std does NOT." Yellow
    Say "                Do not place the two stds side by side as if they were the same quantity." Yellow
    Say "             For a std comparable to Table 3: run seed $($SeedList[0]) with -Fresh first," Yellow
    Say "             then $(($SeedList | Select-Object -Skip 1) -join ',') with -SkipP1 (same checkpoint_dir)." Yellow
    Say ''
}

Say ("  [eta] ~{0:F1}h/seed  x {1} seed = ~{2:F1}h" -f $c.est_h, $SeedList.Count, ($c.est_h * $SeedList.Count)) Cyan
if ($Phase4Only) {
    Say ("  [eta] -Phase4Only: the figure above is for a FULL run. Phase 4 + " +
         "inference is much cheaper.") DarkGray
}

if (-not $DryRun -and -not (Test-Path $LogDir)) {
    New-Item $LogDir -ItemType Directory -Force | Out-Null
}

# ===========================================================================
#  EXTRA-INIT CACHE: copy the UBG seed set sideways between seeds
# ===========================================================================
#                             length k, otherwise abort.
$cacheName = "p2_extra_init_${Dataset}_k${k}_seed42_ubg.json"

function Copy-ExtraInitCache([int]$TargetSeed) {
    if (-not $c.ubg) { return }
    $dst = Join-Path (Join-Path $CheckpointDir "seed$TargetSeed") $cacheName
    if (Test-Path $dst) {
        Say "  [cache] $cacheName already present in seed$TargetSeed" DarkGray
        return
    }
    $src = Get-ChildItem -Path $CheckpointDir -Filter $cacheName -Recurse `
                         -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $src) {
        Say "  [cache] $cacheName not found anywhere -- this seed will create it" DarkGray
        return
    }
    try {
        $cj  = Get-Content $src.FullName -Raw | ConvertFrom-Json
        $nod = @($cj.ubg_init)
        if ($nod.Count -ne $k) {
            Say "  [cache] SKIPPING $($src.FullName): ubg_init has length $($nod.Count) != $k" Yellow
            return
        }
    } catch {
        Say "  [cache] SKIPPING $($src.FullName): corrupt JSON -- $($_.Exception.Message)" Yellow
        return
    }
    New-Item (Split-Path $dst -Parent) -ItemType Directory -Force | Out-Null
    Copy-Item $src.FullName $dst -Force
    Say "  [cache] copy $($src.FullName)  ->  $dst  (safety net; no-op if the baselines JSON hits)" Green
}

# ===========================================================================
#  PHASE 1: share h_v between seeds  (only with -SkipP1)
# ===========================================================================
$p1Name     = "h_v_${Dataset}.pt"
$p1Manifest = Join-Path $LogDir 'B0_p1_manifest.csv'

$p1Expect = @()

function Get-Sha16([string]$path) {
    try { return (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }
    catch { return 'n/a' }
}

function Resolve-P1([int]$TargetSeed, [bool]$Peek = $false) {
    $dstDir = Join-Path $CheckpointDir "seed$TargetSeed"
    $dst    = Join-Path $dstDir $p1Name

    if (-not $SkipP1) {
        return @{ use = $false; mode = 'computed'; sha = ''; src = '' }
    }

    if (Test-Path $dst) {
        $sha = Get-Sha16 $dst
        Say "  [P1] seed$TargetSeed already has $p1Name (sha=$sha) -> --skip_p1 (same seed, does not affect std)" Green
        return @{ use = $true; mode = 'own'; sha = $sha; src = "seed$TargetSeed" }
    }

    $src = $null
    foreach ($cand in $SeedList) {
        if ($cand -eq $TargetSeed) { continue }
        $p = Join-Path (Join-Path $CheckpointDir "seed$cand") $p1Name
        if (Test-Path $p) { $src = @{ path = $p; seed = $cand }; break }
        if ($Peek -and ($script:p1Expect -contains $cand)) {
            $src = @{ path = $p; seed = $cand }; break
        }
    }

    if (-not $src) {
        Say "  [P1] $p1Name not found in any seed of $($SeedList -join ',') -> this seed COMPUTES P1 itself" DarkGray
        return @{ use = $false; mode = 'computed'; sha = ''; src = '' }
    }

    $sha = Get-Sha16 $src.path
    if (-not $Peek) {
        New-Item $dstDir -ItemType Directory -Force | Out-Null
        Copy-Item $src.path $dst -Force
    }
    Say ''
    Say "  [P1] sharing the Phase 1 representation across seeds$(if ($Peek) { '  [DryRun: not copied yet]' })" Cyan
    Say "       copy  seed$($src.seed)/$p1Name  ->  seed$TargetSeed/  (sha=$sha)" Cyan
    Say "       Matches what the PUBLISHED runs did: in" DarkGray
    Say "       'Ablation 42 43 44\facebook.txt' all three seeds 42/43/44 report" DarkGray
    Say "       'P1 (GNN embed) 4286.9s', identical to 0.1s => h_v was already" DarkGray
    Say "       shared. So this is NOT a protocol change," DarkGray
    Say "       it just makes explicit what already happened." DarkGray
    Say "       (the std of $Dataset is therefore the P2-P4 variance; if the Table 3 caption" DarkGray
    Say "        should say so, take the figures from $p1Manifest)" DarkGray
    Say ''
    return @{ use = $true; mode = 'shared'; sha = $sha; src = "seed$($src.seed)" }
}

function Write-P1Manifest([int]$s, $p1) {
    if (-not (Test-Path $p1Manifest)) {
        'dataset,k,seed,p1_mode,p1_sha,p1_src,ts' |
            Out-File $p1Manifest -Encoding ASCII
    }
    ('{0},{1},{2},{3},{4},{5},{6}' -f $Dataset, $k, $s, $p1.mode, $p1.sha, $p1.src,
        (Get-Date -Format 'yyyy-MM-ddTHH:mm:ss')) |
        Out-File $p1Manifest -Encoding ASCII -Append
}

# ---------------------------------------------------------------------------
#  ARM MANIFEST.  gim_{ds}_k{k}_seed{s}.json carries no arm tag, so with
#  two or more arms the owning arm can only be recovered from arm_config
#  inside the JSON (train_gim.py:3109+, p4_cem_decode at :3149).  This CSV
#  is the cross-check that lives outside the JSON.
# ---------------------------------------------------------------------------
$armManifest = Join-Path $LogDir 'B0_arm_manifest.csv'

function Write-ArmManifest([int]$s) {
    if (-not (Test-Path $armManifest)) {
        ('dataset,k,seed,loops,loops_from_cfg,decode,alloc_lam,fresh,' +
         'phase4_only,skip_p1,arm_tag,results_json,ts') |
            Out-File $armManifest -Encoding ASCII
    }
    ('{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12}' -f
        $Dataset, $k, $s, $nLoops, $c.loops, $Decode, $lamStr,
        [bool]$Fresh, [bool]$Phase4Only, [bool]$SkipP1, $tag,
        (Join-Path $ResultsDir "gim_${Dataset}_k${k}_seed${s}.json"),
        (Get-Date -Format 'yyyy-MM-ddTHH:mm:ss')) |
        Out-File $armManifest -Encoding ASCII -Append
}

# ===========================================================================
#  RUN
# ===========================================================================
$nOk = 0
$nBad = 0
$tAll = Get-Date

foreach ($s in $SeedList) {
    $log  = Join-Path $LogDir "B0_${Dataset}_k${k}_seed${s}.log"

    $p1 = Resolve-P1 $s ([bool]$DryRun)
    if ($p1Expect -notcontains $s) { $p1Expect += $s }

    $argv = @('-u', '-X', 'utf8', 'scripts/train_gim.py',
              '--dataset', $Dataset, '--k', "$k", '--seed', "$s",
              '--device', $Device,
              '--results_dir', $ResultsDir,
              '--checkpoint_dir', $CheckpointDir,
              '--n_loops', "$nLoops") + $COMMON_EFF + $ARM
    # --p2_extra_init is read only by Phase 2 (train_gim.py:443), so it is inert
    # under --skip_p2 and is not passed there.
    if ($c.ubg -and -not $Phase4Only) { $argv += @('--p2_extra_init', 'ubg') }
    if ($p1.use)  { $argv += '--skip_p1' }

    Say ''
    Rule DarkCyan
    Say "  seed=$s   ->  $log" Cyan
    Say "  arm  = $tag   (n_loops=$nLoops, decode=$Decode, lam=$lamStr)" Cyan
    Say "  P1   = $($p1.mode)$(if ($p1.src) { " (from $($p1.src), sha=$($p1.sha))" })" DarkGray
    Say ("  python " + ($argv -join ' ')) DarkGray
    Rule DarkCyan

    if ($DryRun) { continue }

    Copy-ExtraInitCache $s
    Write-P1Manifest $s $p1
    Write-ArmManifest $s

    $t0 = Get-Date
    & python $argv 2>&1 | Tee-Object $log
    $rc = $LASTEXITCODE
    $dt = (Get-Date) - $t0

    # P1MAP keeps the LAST record for each (dataset,seed), so this line overwrites.
    if ($SkipP1 -and $p1.mode -eq 'computed') {
        $made = Join-Path (Join-Path $CheckpointDir "seed$s") $p1Name
        if (Test-Path $made) {
            $p1.sha = Get-Sha16 $made
            $p1.src = "seed$s"
            Write-P1Manifest $s $p1
            Say "  [P1] seed$s created $p1Name  sha=$($p1.sha)" DarkGray
        }
    }

    $rp = Join-Path $ResultsDir "gim_${Dataset}_k${k}_seed${s}.json"
    if ($rc -eq 0 -and (Test-Path $rp)) {
        $nOk++
        Say ("  [ok] seed $s finished in " + $dt.ToString('hh\:mm\:ss') + "  -> $rp") Green
    } else {
        $nBad++
        Say ("  [ERROR] seed $s  exit=$rc  after " + $dt.ToString('hh\:mm\:ss')) Red
        if (-not (Test-Path $rp)) { Say "        not found: $rp" Red }
        Say "        see log: $log" Red
        Say "        the remaining seeds will still be tried (each seed is independent)" Yellow
    }
}

Say ''
Rule
if ($DryRun) {
    Say "  DryRun -- nothing was run." Yellow
} else {
    Say ("  $Dataset : $nOk ok / $nBad failed   total " + ((Get-Date) - $tAll).ToString('d\.hh\:mm\:ss')) Cyan
    Say "  arm: $tag   ->  $ResultsDir" Cyan
    if ($SkipP1) {
        Say "  P1 manifest: $p1Manifest  (b0_collect.ps1 reads this file for V1/V5)" DarkGray
    }
    Say "  Arm manifest: $armManifest" DarkGray
    Say "  Collect results:  powershell -File scripts\b0_collect.ps1 -Verify" DarkGray
    if ($Decode -ne 'topk') {
        Say ("  REMEMBER: read the 'CEM best_F' line and the block '*** HEADLINE NUMBER IS NOT " +
             "FROM THE MODEL ***'") Yellow
        Say ("       in the log before concluding anything about " +
             "decode=$Decode.") Yellow
    }
}

if ($UpToP3) {
    $fsCkpt = "$CheckpointDir/seed$($SeedList[0])"
    $fsGrid = '0 0.1 0.25 0.5 0.75 1.0 1.5 2.0 3.0 5.0'
    Say ''
    Say "  === STEP (2): measure lam -- NOT counted in model time ===" Cyan
    Say "  pick_lam runs no MC at all (funded_spread.py:256-270 only counts" DarkGray
    Say "  funded_ids) => costs seconds, not hours." DarkGray
    Say ''
    Say "  ELITE pass (use THIS pass to choose lam*):" Cyan
    Say ("    python -u scripts/funded_spread.py --dataset $Dataset --k $k " +
         "--alpha 0.5 --checkpoint_dir $fsCkpt --p3_latent_dim 256 " +
         "--p3_hidden 512 --use_elites --top_k 20 --base_n 20 --mc 500 " +
         "--eval_seed 42 --lam_grid $fsGrid " +
         "--out funded_spread_${Dataset}_k${k}_dz256_elite.json") Gray
    Say ''
    Say "  PRIOR pass (elite-vs-prior diagnostic):" Cyan
    Say ("    python -u scripts/funded_spread.py --dataset $Dataset --k $k " +
         "--alpha 0.5 --checkpoint_dir $fsCkpt --p3_latent_dim 256 " +
         "--p3_hidden 512 --n_z 32 --base_n 32 --mc 500 " +
         "--eval_seed 42 --lam_grid $fsGrid " +
         "--out funded_spread_${Dataset}_k${k}_dz256_prior.json") Gray
    Say ''
    Say "  If the script prints '--base_n=N < n_z=M', set --base_n M and run" Yellow
    Say "  again. Do not ignore that line -- it is exactly where the 65% inflation comes from." Yellow
    Say ''
    Say "  READ THIS FIRST: the '[cert] L_k(0.5) = ?' line." Yellow
    Say "  L_k = 1  =>  funded_min = funded_max = 1 at EVERY lam, n_distinct = 1," Yellow
    Say "               i.e. alloc CANNOT differ from cover whatever lam is." Yellow
    Say "               Then lam is meaningless, and the alloc branch for $Dataset should be dropped entirely." Yellow
    Say ''
    Say "  Then step (3):" Cyan
    Say ("    scripts\b0.ps1 $Dataset $($SeedList -join ',') -Decode alloc " +
         "-AllocLam <lam*> -Phase4Only") Gray
    Say ''
    Say "  lam* depends on the DECODER => it depends on the seed. Measure lam SEPARATELY for each seed" Yellow
    Say "  (switch --checkpoint_dir to the matching seed). If the 3 seeds yield 3 lam*" Yellow
    Say "  that differ, report per-seed lam; do NOT take the lam* of seed" Yellow
    Say "  $($SeedList[0]) and apply it to all three, then report one std." Yellow
}
Rule

if ($nBad -gt 0) { exit 1 }
exit 0
