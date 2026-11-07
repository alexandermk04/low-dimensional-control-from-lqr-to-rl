
# Contents
## Basics
- Short Revision of Basics (State Space Model, Gain, LQR)
- Intro of our Loop (Inflation + Noise)
- Our choices: Q, R matrix, when are they applied, etc.

## Part One
- Solvers intro (Model based / Model free)
- Results model-based
- Results model-free
- collect findings
- Why does measurement noise affect pure policy gradient more (proof + data)

## Part Two
- Short Intro to RL (PPO)
- Our different extractor architectures and how they work
- Policy Sizes comparison under large
- Results with and without noise
- collect findings

## Part Three
- short mention that we scaled it up to pixel size as well, and what we took from it, but not as important
- Short Intro of our Environment (Comparison of how it moves really, vs. how the agent sees it, video, side by side)
- General results + analysis of how well the encoders capture the states in the latent
- Noise results, emphasis on screen exits (video side by side of real movement, camera movement, camera with noise movement)
- collect findings

# Conclusions
- check the list, what can / can't we say?
- what would I have done differently now?
- what improvements / future experiments must be done


## Idea
- keep visual "list" of our findings throughout on the presentation
- cross low-dimensional less affected by measurement noise off
- this list is then used in the end to derive conclusions and future research directions