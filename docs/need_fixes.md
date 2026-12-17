## Fixes I should make to the project

In this file I will note everything I should fix later. In every change I will note the problem and what I should change. Each problem will have a flag done and I will note with yes or no if it has finished.

## 17/12/2026
- Old comments: some header comments still describe an older, shorter pipeline. For example, pw_feeder.v:13-19 says the sum is ready after 2 cycles, but the code takes 8. The last section of the page lists the timing comments that are wrong, so they don't confuse you.
- Done: No

- A late check: the simulation-only check in pw_feeder.v:489-497 seems to test the previous layer's size, not the current one. It does not affect the hardware, and I have not confirmed it in simulation.
- Done: No

- The unexplained 0.25 ms on the board: the lab notebook puts it on the processor side. Your simulation uses an almost ideal DDR, so real DDR delay could also be part of it. Nobody has measured this yet.
- Done: No