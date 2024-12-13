NOTE: I ran all this stuff with P=2, T=100, episodes=30, which are low parameters but it makes it run faster.

mvt and multiplayer training are completed and funtional for the normal and polarized environments. 
You can run normal_mvt.py, normal_multiplayer.py, polarized_mvt.py, polarized_multiplayer.py and see
a full training session and the graphs of its data without issue.
- I left some images from them in project_images. (The results graph might be unscaled for multiplayer)

THE PROJECT IS DUE AT MIDNIGHT AND THEY ARE NOT ACCEPTING LATE WORK. IT IS WORTH 30% OF OUR GRADE

TODO:
- write test functions to test the agent after its trained (multiple times?)
    - Should be similar to train loop but without updating learner I think
- IMPROVE THE LEARNER
    - It does not seem to be generally good at figuring out good policy in either environment.
    In the normal, which mvt should have an advantage over it, it will sometimes win the election but then switch far away
    from the winning policy. In the polarized, for which mvt should be very weak, the learner still manages to lose half the time.
    - Due to this behavior, I'm not sure adding higher params will solve this.
- Do multiple train/tests on the learner for consistency and graph these for the writeup
- Do the results and discussion section of the writeup
    - Even if the learner isn't great, explain the things we tried to do to help the learner (see bottom)

UNSOLVED PROBLEMS:
- The learner will win the election in one episode and then throw away the winning policy in the next.
The learner is also generally not very good. (Why does it often push policy to 10 or 0 in normal env?)
    - I tried to fix this by changing the reward function to be piecewise and give a massive reward for 
    winning the EC in the last time step, but this didn't work.

- Slow runtime - the culprit is the step() function of the environment, which is a big loop.
    - I have band-aid fixed this by dividing the voters in each state by 100000, rounded to nearest whole (Wyoming now has 5 voters)
    - its still really slow if you want to do more than one iteration for consistency
    - Not an ideal fix but best I could come up with right now
    - the old state_vals values are still in US_election.py

If extra time:
Red States/Blue States scenario
- just need to find 3-5 "most important" political issues and statewide issue polling on each
- modify environment code to generate voters with different means for each state

SOLVED PROBLEMS:
Electoral college votes now a part of state space (index[-2]) and on graph (on same graph as pop vote)
- state space now has 54 + P indices
Numerical instability of weighted_probs
- Replaced the division by sum regularization in _select_action with softmax
Polarized_MVT and Normal_mvt and MAPPO counterparts are complete, the learner just sucks at them.

Stuff we tried to improve learner (add more):
- weight state space based on electoral college votes
- reduce number of policies
- reduce number of voters
- give larger payout to learner at final time step if they win the electoral college