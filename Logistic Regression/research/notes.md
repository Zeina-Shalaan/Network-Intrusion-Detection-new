UNSW-NB15 binary label is heavily attack-weighted (train: 68% attack, test: 55% attack). Binary accuracy will be easy; rare-category recall will be the discriminating metric. Worms (44 test) and Shellcode (378 test) are the stress cases. Generic+Exploits+Fuzzers = 91,577 / 119,341 attacks (77%) — a majority-class bias risk.

id excluded from model inputs. Evidence: mean label by id-decile jumps from 0.000 (deciles 0–1) to 1.000 (deciles 7–9) in the official training file, and id is strictly monotonic in both files. id is a row-ordering artifact, not a traffic feature. Including it would produce a leaky, non-generalizable classifier. The official test file resets id to 1, so an id-based model would also fail catastrophically at deployment.

Duplicate feature vectors: 74,301 / 175,341 = 42.38% in training (excluding id/label/attack_cat). Not removed — the official test set must be evaluated unchanged, and dedup would change class balance and comparability. Duplicates are concentrated in high-frequency categories, which amplifies the rare-category imbalance argument for RQ3. Reported as a limitation.

tem	Decision	Evidence
Missing values	None in train or test → no imputation needed	Cell 8
±inf in numeric features	None → no inf-handling needed	Cell 8
Categorical features	proto, service, state (plus attack_cat which is excluded from features)	Cell 9
Numeric features	41 numeric columns total (includes id and label, both removed) → 39 usable numeric features	Cell 9
id	Dropped — leakage vector	Cell 10
attack_cat	Dropped from features — stored separately, row-aligned, for RQ3	Cell 7 + Section 4
label	Target only	Section 1
Duplicates	Not removed — documented limitation	Cell 11
So the raw feature count before encoding is:

text
39 numeric (41 − id − label) + 3 categorical (proto, service, state) = 42 raw features
This will expand when we one-hot encode proto/service/state. Section 4 requires a consistent feature set across all four members — I'll note the exact post-encoding column list once we build the encoder in Step 4, and you'll share it with the team for confirmation.

Feature set locked (42 raw): 39 numeric (traffic flow statistics — dur, spkts, dpkts, sbytes, dbytes, rates, TTLs, loads, loss, packet timing, jitter, TCP window/seq, TCP handshake timings, byte means, connection counters, FTP/HTTP counters, SM-IP flag) + 3 categorical (proto, service, state). Excluded from features: id (leakage), label (target), attack_cat (analysis-only, RQ3).

Validation split: 80/20 stratified on label, random_state=42. Train=140,272 / Val=35,069. Attack rate preserved at 0.681 on both sides. Worms validation count = 28, flagged as low but estimable; official test Worms n=44 is the reported figure and its recall has ±~10 pp uncertainty from sample size alone (report as a limitation)

Also record — for the RQ1 discussion later:

Official train attack rate (0.681) ≠ official test attack rate (0.550). This is a prior shift, not corruption. Precision measured on validation will overstate precision on the test set. FPR and recall are less affected by prior shift. This is why we declare the FPR threshold in advance (Section 7.1) rather than tuning to hit a target FPR on the test set.
