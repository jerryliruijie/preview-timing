# When Does a Preview Arrive Too Late for a Memory-Limited Agent?

Use CPython 3.12.5 and run the commands from the repository root. Install dependencies inside a virtual environment.
Node.js 24.14.0 is used only in the filtered-report cross-checks. Use a clean
environment. The game wheel has older dependency pins so install it last.

    python -m pip install -r requirements.txt
    python -m pip install --no-deps memory-gym==1.0.2
    python -B lab/phase22/reproduce.py
    python -B lab/phase22/reproduce.py --grid
    python -B lab/phase21/reproduce.py
    python -B lab/phase21/reproduce.py --native
    python -B lab/phase21/reproduce.py --prior --replay

Each reproduce.py command verifies the SHA-256 manifest before and after the selected
checks. The first Python check verifies the new comparisons, count prior, paired statistics,
single-frame rule and independent five-frame calculation. The second also
rebuilds the 381 schedule curves and checks independent implementations.
Allow several minutes and several GiB of available RAM. The third verifies
both named schedules and the formal checks from the earlier version.
The fourth reruns the independent seed panel. The fifth recomputes the
earlier exact comparisons and replays the original ten-command policies.
Omit --replay for the latter's numerical checks only. Full table construction
can take minutes on a CPU. No API keys, network access or GPU are used
by the experiments. Run the scripts with assertions enabled. The local
design notes in Chinese are dated by collection order only and do not
constitute a public preregistration.

## Data and methods

* lab/phase22/sweep solves the 126 six-block schedules and computes swap and
  peak statistics. A key lists block lengths in order. Values are fractions
  in order of increasing preview delay, from zero to ten. crosscheck.py
  compares every conditional value to the recursion in phase21/follow/spacing.py.
  stress extends the calculation to two through five blocks. diagnostic
  checks representatives of each additional multiset. match.py implements
  the block polynomial. compare.py compares peak sets to those of three
  fixed rules and verifies both shared curves of the context experiment.
  context/context_check.py factors at the boundary of the five-frame block.
  longer.py and diagnostic/eleven.py handle the selected length-11 test.
  policy_audit.py switches the decoder while holding the policy fixed.
  single.py compares Proposition 1 to a clairvoyant enumeration.
* lab/phase21/follow/bridge.py computes the control on both physical schedules.
  paired.py recovers the two differences of differences. profile.json records
  one Windows CPU observation for the two physical schedules. To collect a
  new timing use profile_exact.py only in a spare copy. It replaces this file.


* lab/phase21/lag contains the terminal rule, column counts and exhaustive
  Bellman check (Theorems 1 and 2). Its verify.py checks verified.json.
  proof/check_sparse.py implements an offline scheduler, online policy and
  action trees (Theorem 3). pairs.py evaluates Theorem 4 and a grid exception.
* grid.py solves the two endpoints on the legal movement distribution.
  enumerate_grid.py checks by separate path lists. delays.py solves all
  eleven delays. restore.py varies the reveal times one at a time.
  grid_red/check.py recomputes the first three points and smaller trees.
  transfer.py compares terminal policies on the same generator.
* native.py uses the optimal actions for the indicated histories. In
  native.json each seed records [start, digest, decisions, number of unique
  executions]. Each decision stores the committed word, the selected
  candidate index at each arrival, and the number of positive rewards.
  I and D denote immediate and deferred clocks. The suffix is preview delay.
  Paired statistics are gains, losses, mean and standard error for the
  shorter delay relative to the longer. All fractions in grid and delays
  data are exact. The floating-point versions are for display.
* lab/phase20/stream.py supplies the fixed-rule replays, using the renderer
  and movement wrapper in lab/phase19/mortar.py. The two panels are disjoint.
  Each run10.json record stores seed, start, image digest, outcomes per
  commitment, then word, read order, reports, previews and eviction list
  per condition. Codes 0..4 are right, down, left, up and stay. The
  chronological and pair-order tasks at other lengths are supplemental.
  analyze20.py checks logs. Its ancillary spatial control reads legacy
  coordinate logs, independent of all timing results.
* lab/phase20/design.py implements maximum-weight path recursions. adaptive.py
  and audit_adaptive.py solve unrestricted late selection. ablate.py switches
  the two priorities. mask_effect.py audits signed mask differences.
  exact/ and factorcheck/ cover the additional first-occurrence analyses.

## Repository conventions

The original experiment paths are preserved. The terminal timing verifier
now compares decoded JSON in memory to keep the reference file intact
across operating systems. This change affects the file check only.
The hash manifest covers the lab tree and requirements.txt. Run a component
directly when editing its source, or create a separate experiment directory.
Use a clean checkout for the full integrity checks.
