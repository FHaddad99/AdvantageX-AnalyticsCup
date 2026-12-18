# AX8J latest checkpoint
Read CONTINUE.md first, then AX8J_Ledger.md and AX8I_Ledger.md. Scoreboard and proportional scaling (display only); viewer index v25.

# AX8I latest checkpoint
Read CONTINUE.md first, then AX8I_Ledger.md. Value-added breakdown pop-up (display only): the kept AX8H model split exactly into its parts; viewer index v19.

# AX8H latest checkpoint
Read CONTINUE.md first, then AX8H_Ledger.md. Court zones and inside-out (preregistered): zone-weighted ground not kept; threes after a paint touch have higher shot quality (+3.2 points, CI 2.1 to 4.4). Replay: reproduce.py MASTER --ax8h.

# AX8G latest checkpoint
Read CONTINUE.md first, then AX8G_Ledger.md. Value of dribbling (preregistered): dribble block kept (held-out error -1.8%, 10/10); value per dribble peaks on dribbles 3-9. Value added = movement + spacing + dribbling + passing. Replay: reproduce.py MASTER --ax8g.

# AX8F latest checkpoint
Read CONTINUE.md first, then AX8F_Ledger.md. General value added (preregistered): passes kept (held-out error -16%, 10/10 games; R2 .49 -> .57); the viewer's value added = movement + spacing + passing. Replay: reproduce.py MASTER --ax8f.

# AX8E latest checkpoint
Read CONTINUE.md first, then AX8E_Ledger.md. Possession value of team spacing (preregistered): positive point estimates but not significant in ten games (+0.038 EP per SD, CI -0.027 to +0.093); viewer unchanged. Replay: reproduce.py MASTER --ax8e.

# AX8D latest checkpoint
Read CONTINUE.md first, then AX8D_Ledger.md. Spacing and screens (preregistered): ball-handler spacing moves kept in value added (-0.56% held-out error, 9/10 games); team spacing level, screen space-gain value and screener execution not kept. Replay: reproduce.py MASTER --ax8d.

# AX8C latest checkpoint
Read CONTINUE.md first, then AX8C_Ledger.md. Movement value added per attacker (preregistered): movement explains 49% of second-to-second change in the advantage line on unseen games vs 13% without (10/10 games); off-ball movement adds on its own (10/10). Shown in the viewer as each attacker's value over the last second. Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax8b --ax8c.

# AX8B latest checkpoint
Read CONTINUE.md first, then AX8B_Ledger.md. The viewer is now a pure analytics tool (Fadi, 18:11 UTC): 60 half-court possessions, live line chart of separation, goal-side margin and most open teammate, with advantage windows; no outcome or value layer. Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax8b.

# AX8A latest checkpoint
Read CONTINUE.md first, then AX8A_Ledger.md. Blow-by recovery and rotation quality (half-court, 771 episodes; 535 closeouts): the defence's response adds no held-out predictive power beyond the triggering advantage (stop rule: no score, viewer unchanged). Leads: provider-detected rotations go with higher possession value; successful responses protect the rim and stop the kick-out. Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax8a.

