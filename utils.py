import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.optimize import fsolve
import scipy.integrate as integrate


def fix_boundary_distance_clo(bd_array, bd_start, bd_end):
    """ heuristically changes the boundary distances in bd_array (representing the boundary
        distances of a clothoid) to limit the jumps to bd_start and bd_end"""
    
    # find point where boundary is between bd_start and bd_end
    mid_bd = abs((bd_start+bd_end)/2)
    half_bd_index = min(range(len(bd_array)), key=lambda i: abs(bd_array[i] - mid_bd))    
    ascending = bd_end > bd_start
    using_bds = False
    using_bde = False

    # boundary distances are equal 
    if bd_start == bd_end:
        for i in range(len(bd_array)):
            bd_array[i] = bd_start
        return bd_array

    # boundary distances are increasing
    if ascending:
        for i in range(half_bd_index, -1, -1):
            if using_bds or bd_array[i+1] < bd_array[i] or bd_array[i] < bd_start:
                bd_array[i] = bd_start  
                using_bds = True
        for i in range(half_bd_index, len(bd_array)):
            if using_bde or bd_array[i] < bd_array[i-1] or bd_array[i] > bd_end:
                bd_array[i] = bd_end
                using_bde = True

    # boundary distances are decreasing
    else:
        for i in range(half_bd_index, -1, -1):
            if using_bds or bd_array[i+1] > bd_array[i] or bd_array[i] > bd_start:
                bd_array[i] = bd_start  
                using_bds = True
        for i in range(half_bd_index, len(bd_array)):
            if using_bde or bd_array[i] > bd_array[i-1] or bd_array[i] < bd_end:
                bd_array[i] = bd_end
                using_bde = True

    return bd_array
         