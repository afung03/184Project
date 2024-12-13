Current changes from the proposal:

UNSOLVED PROBLEMS:
?sparse rewards?
MAPPO is incomplete
slow runtime
- I have band-aid fixed this by diviging the voters in each state by 100000, rounded to nearest whole (Wyoming now has 5 voters)
- Not an ideal fix but best I could come up with right now


SOLVED PROBLEMS:
Electoral college votes now a part of state space (index[-2]) and on graph (on same graph as pop vote)
- state space now has 54 + P indices
Numerical instability of weighted_probs
- Replaced the division by sum regularization in _select_action with softmax

Stuff we tried to improve learner:
- weight state space based on electoral college votes
- reduce number of policies
- reduce number of voters
- increase weight of 