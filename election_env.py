import gym
import numpy as np

class ElectoralCollege(gym.env):
    def __init__(self, candidate1_policy, candidate2_policy, V, P):
        # num voters
        self.V = V
        # num policy issues
        self.P = P
        # state setup [name, electoral votes, number of registered voters (thousands)]
        # DC is included for total of 51 entries
        # EC vote data from https://www.archives.gov/electoral-college/allocation
        # State pop data from https://www.federalregister.gov/documents/2024/03/29/2024-06666/estimates-of-the-voting-age-population-for-2023
        self.state_vals = [["Alabama", 9, 3977628], ["Alaska", 557899], ["Arizona", 5848310], ["Arkasas", 6, 2362124], ["California", 54, 30519524],
                           ["Colorado", 10, 4662926], ["Connecticut", 7, 2894190], ["Delaware", 3, 819952], ["District of Columbia", 3, 552380], ["Florida", 30, 18229883],
                           ["Georgia", 16, 8490546], ["Hawaii", 4, 1141525], ["Idaho", 4, 1497384], ["Illinois", 19, 9844167], ["Indiana", 11, 5274945],
                           ["Iowa", 6, 2476882], ["Kansas", 6, 2246209], ["Kentucky", 8, 3509259], ["Louisiana", 8, 3506600], ["Maine", 4, 1146670],
                           ["Maryland", 10, 4818337], ["Massachusetts", 11, 5659598], ["Michigan", 15, 7925350], ["Minnesota", 10, 4436981], ["Mississippi", 6, 2259864],
                           ["Missouri", 10, 4821686], ["Montana", 4, 897161], ["Nebraska", 5, 1497381], ["Nevada", 6, 2508220], ["New Hampshire", 4, 1150004],
                           ["New Jersey", 14, 7280551], ["New Mexico", 5, 1663024], ["New York", 28, 15611308], ["North Carolina", 16, 8498868], ["North Dakota", 3, 599192],
                           ["Ohio", 17, 9207681], ["Oklahoma", 7, 3087217], ["Oregon", 8, 3401528], ["Pennsylvania", 19, 10332678], ["Rhode Island", 4, 892124],
                           ["South Carolina", 9, 4229354], ["South Dakota", 3, 697420], ["Tennessee", 11, 5555761], ["Texas", 40, 22942176], ["Utah", 6, 2484582],
                           ["Vermont", 3, 532828], ["Virginia", 13, 6834154], ["Washington", 12, 6164810], ["West Virginia", 13, 1417859], ["Wisconsin", 10, 4661826],
                           ["Wyoming", 3, 454508]]
        