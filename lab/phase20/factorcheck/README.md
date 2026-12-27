# Exact whole-word recovery with known axis previews

Run from the repository root with Node.js and Python 3. No packages are required.

```text
node lab/phase20/factorcheck/joint.js
python -B lab/phase20/factorcheck/short_check.py
node lab/phase20/factorcheck/six.js
python -B lab/phase20/factorcheck/recheck.py
```

## Exact result

The first command optimizes adaptive new-only reads at ten commands, with all H/V/stay previews given in advance. It allows every frame to be read at most once, in any order. The start is public and uniform on 25 cells. The decoder must commit to the entire word before movement. A direction is reported only on its first read in decode order. Each legal move or stay is equally likely at the departure cell.

| Policy | Success numerator over 25 × 60¹⁰ | Success |
| --- | ---: | ---: |
| Optimal adaptive new-only | 8310136453618485312 | 54.97378537% |
| Six immediate full reports, ambiguity priority | 8374708504506320892 | 55.40094683% |
| Six deferred full reports, ambiguity priority | 9268158720404652264 | 61.31136006% |

The first fraction reduces to 4809106743992179/8748000000000000. The deferred full policy gains 6.33757469 percentage points. The immediate full policy gains 0.42716147 points.

## Why the joint dynamic program is exact

Fix a start and preview. The horizontal and vertical sign strings determine a word uniquely. Legality restricts each coordinate separately. Therefore the possible words form a Cartesian product. Keep the true joint weight of each pair, multiplying 20, 15, or 12 per departure at a corner, another edge cell, or an interior cell, respectively. This is the probability given the start multiplied by 60 to the power of the word length. No conditional renormalization is needed.

Fix any policy's random tape. Its next frame is determined by the transcript. A stay report can be simulated from the known preview and earlier stays. Every other report tests one axis only, because the two direction alphabets are disjoint. Every transcript thus restricts the set of possible pairs to a rectangle X × Y. The distribution within the rectangle may remain dependent.

Use one node per axis with its surviving sign strings and the set of signs already reported. Once both signs have appeared all further reports on the axis are empty. Until then, reading a position that varies across the surviving strings distinguishes its two signs. An empty report identifies the unique previously reported sign. Every such varying position is unread, since the surviving strings agree at any prior position read before saturation.

A constant position can be omitted. Its report is known. A controller can continue simulating the original policy by recording this sign internally and suppressing a later actual report of the same sign if necessary. This simulation still uses each remaining position at most once. Saturated axes also need no further read. Thus retaining a mask of used positions is unnecessary for this unrestricted-order optimum.

Write A and B for the two nodes. Each informative read in A produces children A− and A+ by filtering the strings and adding the observed sign to the reported set. B has analogous children. For each possible read in A compute V(A−,B) + V(A+,B), and for each possible read in B compute V(A,B−) + V(A,B+). Take the largest candidate across both axes. If neither axis has a split, return the largest single joint weight in the rectangle. This is the correct terminal gain for one whole-word guess. A split never decreases the gain because the previous guess can be retained in its own child. Each child has strictly fewer surviving pairs. Induction gives both an upper bound and a policy attaining it. Fixing a random tape loses nothing since a randomized policy averages deterministic gains.

The script sums the initial values across all previews and starts, using grid reflections and transposition. It verifies the total probability at each representative start and the count of 67,818,453 start–word pairs. At most 432 pairs occur per preview and start, checked at runtime. All partial sums per preview are bounded by 432 × 20¹⁰ < 2⁵³, so integer multiplication and addition are exact. Accumulation over previews uses BigInt.

## Cross-checks

The second command enumerates legal trajectories and queries for lengths one through six, independently checking every representative start against the joint dynamic program. It explicitly retains the unread indices and the full five-direction seen set. It tests even constant positions and computes each report by set difference.

The third command independently enumerates all 67,818,453 start–word pairs. For each preview it simulates both six-read calendars with tie breaking by oldest frame. It maximizes the trajectory weight within each precise report history and checks the normalization at all 25 starts.

The last command checks the product upper bound. On one axis use a factor 5 on the boundary and 4 elsewhere. On the other use 4 and 3. The products at the four boundary combinations are 20, 15, 16, 12. Each dominates the true weight. The swapped assignment also works. For either assignment the optimal joint gain equals the product of the two single-axis gains. At terminal rectangles the maximal product factors. For an A split the B value is common to both terms, and for a B split the A value is common. Induction gives the claim even with adaptive interleaving. The smaller majorant gain for each start and preview gives the overall upper bound 15732657761286077/26244000000000000, or about 59.94763665%.
