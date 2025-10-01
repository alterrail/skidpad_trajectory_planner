import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.optimize import fsolve
import scipy.integrate as integrate
from utils import fix_boundary_distance_clo

fig, ax = plt.subplots(1,1)

# ----------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------
# distance between end
start_distance = 6.05           # (6.05m for official cones)
end_distance = 14.5             # (14.5m for official cones)
distance_from_border = 1      # should be between 0 and 3 (meters, not counting width of car)
n_points_straight = 70
n_points_clos = 40 
n_points_clom = 70 
n_points_cloe = 40 
n_points_laps = 200
start_angle = np.pi/2          # should never be 0, can be extremely low but not zero  
middle_angle = np.pi/3
end_angle = np.pi/8
vel_end_ss = 7                  # parameters for handmade velocity profile 
vel_end_clos = 9
vel_end_rl1 = 10
vel_end_rl2 = 10
vel_end_clom = 8
vel_end_ll1 = 10
vel_end_ll2 = 10
vel_end_cloe = 8
vel_end_es = -15 
angle_const_vel_laps = np.pi/4  # angle at which car reaches constant vel in 1st lap on each side


#-----------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------
distance_to_the_end = start_distance + 21.25 + end_distance
small_radius = 7.625
large_radius = 10.625
traj_radius = small_radius + distance_from_border
curv_lap = 1 / traj_radius
# functions for clothoid calculations
def cos_squared(x):
    return np.cos(x*x) 
def sin_squared(x):
    return np.sin(x*x)


#-----------------------------------------------------------------------------------------------------
# PLOTTING THE TRACK (not important for the trajectory, only for visualisation)
#-----------------------------------------------------------------------------------------------------

a = 0.77 # found by testing by hand, should never change
thetal = np.linspace(2*np.pi-a, a, 100)
xl = large_radius * np.cos(thetal) - 9.125
yl = large_radius * np.sin(thetal) + 10.625 + start_distance
thetar = np.linspace(-np.pi+a, np.pi-a, 100)
xr = large_radius* np.cos(thetar) + 9.125
yr = large_radius * np.sin(thetar) + large_radius + start_distance
# vertical lines
plt.vlines([-1.5,1.5], 0, 3.25+start_distance, colors = "blue")
plt.vlines([-1.5,1.5], 18 + start_distance, 21.25+start_distance+end_distance, colors="blue")
# circles
small_left_circle = Circle((-9.125, large_radius+start_distance), small_radius, fill=False, color="blue")
small_right_circle = Circle((9.125, large_radius+start_distance), small_radius, fill=False, color="blue")
ax.add_patch(small_left_circle)
ax.add_patch(small_right_circle)
plt.plot(xl,yl, linewidth = 1, color="blue")
plt.plot(xr,yr, linewidth = 1, color="blue")


#-----------------------------------------------------------------------------------------------------
# START STRAIGHT + START CLOTHOID (TRAJ CURVATURE AND BOUNDARY DISTANCES)
#-----------------------------------------------------------------------------------------------------

# trajectory for the first transition curve and start straight
vertical_distance_link_point_begin = large_radius + traj_radius * np.sin(start_angle)
t_s = np.sqrt(start_angle)
# non linear equation to find the scaling factor
def fs(x):
    return [x[0]*integrate.quad(sin_squared,0,t_s)[0] - 18.25/2 + traj_radius * np.cos(t_s*t_s)]
scaling_factor_s = fsolve(fs, [10])[0]

length_clo_s = scaling_factor_s * t_s
ps = np.linspace(0,t_s, n_points_clos)
xclos = scaling_factor_s * np.array([integrate.quad(sin_squared, 0, ti)[0] for ti in ps])
yclos = scaling_factor_s * np.array([integrate.quad(cos_squared, 0, ti)[0] for ti in ps])
length_ss = start_distance + vertical_distance_link_point_begin - yclos[-1]
yclos += length_ss

# curvature
ks = curv_lap/length_clo_s
curv_clos = [-scaling_factor_s*ti*ks for ti in ps][:-1]
yss = np.linspace(0, length_ss, n_points_straight)
xss = [0 for i in yss]
curv_ss = [0 for i in xss][:-1]
bdr_ss = [1.5 for i in xss][:-1]
bdl_ss = [1.5 for i in xss][:-1]

# boundary distance right
x_rb_clos=[]
y_rb_clos=[]
bdr_clos=[]
# finding the right boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(ps[:-1])):
    def f(x):
        return [(x[0]-9.125)**2 + (x[1]-large_radius-start_distance)**2 -small_radius**2,
                
               x[1] + np.tan(ps[i])*x[0] -  yclos[i] - np.tan(ps[i])*xclos[i]]
    xc,yc = fsolve(f,[3, start_distance + large_radius])
    if yc <= start_distance + large_radius:
        xc = 1.5
    x_rb_clos.append(xc)
    y_rb_clos.append(yc)
    bdr_clos.append(np.linalg.norm([xclos[i]-xc, yclos[i]-yc]))

#points taken to calculate boundary distance
#plt.scatter(x_rb_clos,y_rb_clos, s = 5)

bdr_clos = fix_boundary_distance_clo(bdr_clos, 1.5, distance_from_border)

# boundary distance right
x_lb_clos=[]
y_lb_clos=[]
bdl_clos=[]
# finding the right boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(ps[:-1])):
    def f(x):
        return [(x[0]-9.125)**2 + (x[1]-large_radius-start_distance)**2 -large_radius**2,
                
               x[1] + np.tan(ps[i])*x[0] -  yclos[i] - np.tan(ps[i])*xclos[i]]
    xc,yc = fsolve(f,[0, start_distance + large_radius])
    if yc <= start_distance + large_radius:
        xc = -1.5
    x_lb_clos.append(xc)
    y_lb_clos.append(yc)
    bdl_clos.append(np.linalg.norm([xclos[i]-xc, yclos[i]-yc]))


#points taken to calculate boundary distance
#plt.scatter(x_lb_clos, y_lb_clos, s = 5)
bdl_clos = fix_boundary_distance_clo(bdl_clos, 1.5, 3-distance_from_border)

# velocity profile
vel_ss = np.linspace(0, vel_end_ss, n_points_straight-1)
vel_clos = np.linspace(vel_end_ss, vel_end_clos, n_points_clos-1)

#-----------------------------------------------------------------------------------------------------
# RIGHT AND LEFT LAPS (TRAJ CURVATURE AND BOUNDARY DISTANCES)
#-----------------------------------------------------------------------------------------------------

length_rl = (2*np.pi-start_angle) * traj_radius + (2*np.pi-middle_angle) * traj_radius
prl1 = np.linspace(np.pi-start_angle, -np.pi, int((2*np.pi-start_angle)/(4*np.pi-start_angle-middle_angle)*n_points_laps+0.5))[:-1]
prl2 = np.linspace(np.pi, -np.pi + middle_angle, n_points_laps-prl1.size)
xrl = np.concatenate((traj_radius * np.cos(prl1), traj_radius * np.cos(prl2))) + 18.25/2
yrl = np.concatenate((traj_radius * np.sin(prl1), traj_radius * np.sin(prl2))) + large_radius + start_distance
curv_rl = [-curv_lap for i in xrl]
bdr_rl = [distance_from_border for i in xrl]
bdl_rl = [3-distance_from_border for i in xrl]
# vel right laps
n_points_vel_rl1 = int((2*np.pi-start_angle-angle_const_vel_laps)/(4*np.pi-start_angle-middle_angle)*n_points_laps+0.5)
vel_rl1 = np.linspace(vel_end_clos, vel_end_rl1, n_points_vel_rl1)
vel_rl2 = np.linspace(vel_end_rl1, vel_end_rl2, n_points_laps - n_points_vel_rl1-1)

# trajectory for the left laps
length_ll = (2*np.pi-middle_angle) * traj_radius + (2*np.pi-end_angle) * traj_radius
pll1 = np.linspace(middle_angle, 2*np.pi, int((2*np.pi-middle_angle)/(4*np.pi-middle_angle-end_angle)*n_points_laps+0.5))[:-1]
pll2 = np.linspace(0, 2*np.pi - end_angle, n_points_laps-pll1.size)
xll = np.concatenate((traj_radius * np.cos(pll1), traj_radius * np.cos(pll2))) - 18.25/2
yll = np.concatenate((traj_radius * np.sin(pll1), traj_radius * np.sin(pll2))) + large_radius + start_distance
curv_ll = [curv_lap for i in xll][:-1]
bdr_ll = [3-distance_from_border for i in xll][:-1]
bdl_ll = [distance_from_border for i in xll][:-1]
# vel left laps
n_points_vel_ll1 = int((2*np.pi-middle_angle-angle_const_vel_laps)/(4*np.pi-middle_angle-end_angle)*n_points_laps+0.5)
vel_ll1 = np.linspace(vel_end_clom, vel_end_ll1, n_points_vel_ll1)
vel_ll2 = np.linspace(vel_end_ll1, vel_end_ll2, n_points_laps - n_points_vel_ll1-1)


#-----------------------------------------------------------------------------------------------------
# MIDDLE TRANSITION (TRAJ CURVATURE AND BOUNDARY DISTANCES)
#-----------------------------------------------------------------------------------------------------

# distances and functions
middle_point_y = start_distance + large_radius
dx = 1.5 - (traj_radius-7.625) + traj_radius*(1-np.cos(middle_angle))
dy = traj_radius * np.sin(middle_angle)

# non linear system solver to find t_m, the angle of rotation matrix and scaling factor
# t_m is defined as the square root of the end tangent angle of the clothoid
def func(x):
    return [x[0]*x[0]+x[1] - middle_angle,
            
            np.cos(x[1]) * x[2]*integrate.quad(sin_squared,0,x[0])[0]
            + np.sin(x[1]) * x[2]*integrate.quad(cos_squared,0,x[0])[0] 
            - dx,

            np.sin(x[1]) * x[2]*integrate.quad(sin_squared,0,x[0])[0]
            - np.cos(x[1]) * x[2]*integrate.quad(cos_squared,0,x[0])[0] 
            + dy]
t_m, rotation_angle, scaling_factor_m = fsolve(func, [1, 1, 15])

# parametrizing the non rotated points of the clothoid
length_clo_m = 2 * scaling_factor_m * t_m
pm = np.linspace(0,t_m,int(n_points_clom/2))
x_mid = scaling_factor_m * np.array([integrate.quad(sin_squared, 0, ti)[0] for ti in pm])
y_mid = -scaling_factor_m * np.array([integrate.quad(cos_squared, 0, ti)[0] for ti in pm])
km = curv_lap/(length_clo_m/2)
curv_half1_clom = [-scaling_factor_m*ti*km for ti in pm][::-1][:-1]
curv_half2_clom = [scaling_factor_m*ti*km for ti in pm][:-1]
curv_clom = curv_half1_clom + curv_half2_clom
curv_clom = curv_clom[1:]

# applying the rotation matrix to the points
rotation_matrix = np.array([[np.cos(rotation_angle), -np.sin(rotation_angle)],[np.sin(rotation_angle),np.cos(rotation_angle)]])
vec = np.array([x_mid,y_mid])
rotated_mid_points_1 = np.dot(rotation_matrix,vec)
rotated_mid_points_2 = -rotated_mid_points_1
rotated_mid_points_1[1] += middle_point_y
rotated_mid_points_2[1] += middle_point_y
rotated_mid_points_1[0] = rotated_mid_points_1[0][::-1]
rotated_mid_points_1[1] = rotated_mid_points_1[1][::-1]
xclom = np.concatenate((rotated_mid_points_1[0][:-1], rotated_mid_points_2[0]))
yclom = np.concatenate((rotated_mid_points_1[1][:-1], rotated_mid_points_2[1]))
xclom = xclom[1:]
yclom = yclom[1:]

# boundary distances right 
x_rb_clom=[]
y_rb_clom=[]
bdr_clom=[]
# flipping the order of pm to solve the systems
pm = pm[::-1][1:]
# finding the right boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(pm)):
    def f(x):
        return [(x[0]-9.125)**2 + (x[1]-large_radius-start_distance)**2 - small_radius**2,
                
               x[1] - np.tan(pm[i]+rotation_angle)*x[0] - yclom[i] + np.tan(pm[i]+rotation_angle)*xclom[i]]
    xc,yc = fsolve(f,[3, start_distance + large_radius])
    if yc >= middle_point_y:
        xc = 1.5
    x_rb_clom.append(xc)
    y_rb_clom.append(yc)
    bdr_clom.append(np.linalg.norm([xclom[i]-xc, yclom[i]-yc]))

#points taken to calculate boundary distance
#plt.scatter(x_rb_clom, y_rb_clom, s = 5)

# boundary distances left
x_lb_clom=[]
y_lb_clom=[]
bdl_clom=[]
# finding the left boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(pm)):
    def f(x):
        return [(x[0]-9.125)**2 + (x[1]-large_radius-start_distance)**2 -large_radius**2,
                
               x[1] - np.tan(pm[i]+rotation_angle)*x[0] - yclom[i] + np.tan(pm[i]+rotation_angle)*xclom[i]]
    xc,yc = fsolve(f,[3, start_distance + large_radius])
    x_lb_clom.append(xc)
    y_lb_clom.append(yc)
    bdl_clom.append(np.sqrt((xclom[i]-xc)**2 + (yclom[i]-yc)**2))

#points taken to calculate boundary distance
#plt.scatter(x_lb_clom, y_lb_clom, s = 5)

# total boundary distances by flipping them for the second part
bdl_clom_copy = bdl_clom
bdl_clom = bdl_clom + bdr_clom[::-1][1:]
bdl_clom = fix_boundary_distance_clo(bdl_clom, 3-distance_from_border, distance_from_border)
bdr_clom = bdl_clom[::-1] 

# vel profile 
vel_clom = np.linspace(vel_end_rl2, vel_end_clom, n_points_clom-2)

#-----------------------------------------------------------------------------------------------------
# END TRANSITION (TRAJ CURVATURE AND BOUNDARY DISTANCES)
#-----------------------------------------------------------------------------------------------------

# t_e is the tangent angle at the end of the clothoid
t_e = np.sqrt(end_angle)
# finding the scaling factor
def f(x):
    return [x[0]*integrate.quad(sin_squared,0,t_e)[0] - 18.25/2 + traj_radius * np.cos(t_e*t_e)]
scaling_factor_e = fsolve(f, [15])[0]

vertical_distance_link_point_end = large_radius - traj_radius * np.sin(end_angle)
length_clo_e = scaling_factor_e * t_e

# parametrization of the angles of the clothoid
pe = np.linspace(t_e, 0, n_points_cloe)
xcloe = -scaling_factor_e * np.array([integrate.quad(sin_squared, 0, ti)[0] for ti in pe])
ycloe = -scaling_factor_e * np.array([integrate.quad(cos_squared, 0, ti)[0] for ti in pe])
ycloe += distance_to_the_end

diff = ycloe[0] - (vertical_distance_link_point_end + start_distance)
ycloe -= diff
ke = curv_lap/length_clo_e
curv_cloe = [scaling_factor_e*ti*ke for ti in pe]
curv_cloe = curv_cloe[:-1]

# boundary distances right
x_rb_cloe=[]
y_rb_cloe=[]
bdr_cloe=[]
# finding the right boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(pe[:-1])):
    def f(x):
        return [(x[0]+9.125)**2 + (x[1]-large_radius-start_distance)**2 -large_radius**2,
                
               x[1] + np.tan(pe[i])*x[0] -  ycloe[i] - np.tan(pe[i])*xcloe[i]]
    xc,yc = fsolve(f,[0, start_distance + large_radius])
    if yc >= start_distance + large_radius:
        xc = 1.5
    x_rb_cloe.append(xc)
    y_rb_cloe.append(yc)
    bdr_cloe.append(np.sqrt((xcloe[i]-xc)**2 + (ycloe[i]-yc)**2))
#print(bdr_cloe)
#points taken to calculate boundary distance
#plt.scatter(x_rb_cloe,y_rb_cloe, s = 5)
val = distance_from_border
bdr_cloe = fix_boundary_distance_clo(bdr_cloe, 3-distance_from_border, 1.5)

# boundary distances left
x_lb_cloe=[]
y_lb_cloe=[]
bdl_cloe=[]
# finding the right boundary distance by finding point meeting circle and perpendicular to the traj
for i in range(len(pe[:-1])):
    def f(x):
        return [(x[0]+9.125)**2 + (x[1]-large_radius-start_distance)**2 -small_radius**2,
                
               x[1] + np.tan(pe[i])*x[0] -  ycloe[i] - np.tan(pe[i])*xcloe[i]]
    xc,yc = fsolve(f,[-3, start_distance + large_radius])
    if yc >= start_distance + large_radius:
        xc = -1.5
    x_lb_cloe.append(xc)
    y_lb_cloe.append(yc)
    bdl_cloe.append(np.sqrt((xcloe[i]-xc)**2 + (ycloe[i]-yc)**2))

#print(bdl_cloe)
#points taken to calculate boundary distance
#plt.scatter(x_lb_cloe, y_lb_cloe, s = 5)
bdl_cloe = fix_boundary_distance_clo(bdl_cloe, distance_from_border, 1.5)

# vel profile
vel_cloe = np.linspace(vel_end_ll2, vel_end_cloe, n_points_cloe-1)


#-----------------------------------------------------------------------------------------------------
# END STRAIGHT (TRAJ CURVATURE AND BOUNDARY DISTANCES)
#-----------------------------------------------------------------------------------------------------

length_es = distance_to_the_end - ycloe[-1]

yes = np.linspace(ycloe[-1], distance_to_the_end, n_points_straight)
xes = [0 for i in yes]
curv_es = [0 for i in xes]
bdr_es = [1.5 for i in xes]
bdl_es = [1.5 for i in xes]

vel_es = np.linspace(vel_end_cloe, vel_end_es, n_points_straight)


#-----------------------------------------------------------------------------------------------------
# POINTS BETWEEN PARTS OF TRAJ FOR DEBUGGING
#-----------------------------------------------------------------------------------------------------

# you can comment in/out these points that stand at the begin/end of each trajectory if needed
#plt.scatter(xss[-1], yss[-1], color = "red", s = 100)     # end of start straight
#plt.scatter(xclos[0], yclos[0], color = "blue", s = 50)   # start of start clothoid
#plt.scatter(xclos[-1], yclos[-1], color = "red", s = 100) # end of start clothoid
#plt.scatter(xrl[0], yrl[0], color = "blue", s = 50)       # start of right laps
#plt.scatter(xrl[-1], yrl[-1], color = "red", s = 100)     # end of right laps
#plt.scatter(xclom[0],yclom[0], color = "blue", s = 50)    # start of middle clothoid
#plt.scatter(0, middle_point_y, color = "blue", s = 50)    # middle point
#plt.scatter(xclom[-1],yclom[-1], color = "red", s = 100)  # end of middle clothoid
#plt.scatter(xll[0],yll[0], color = "blue", s = 50)        # start of left laps
#plt.scatter(xll[-1],yll[-1], color = "red", s = 100)      # end of left laps
#plt.scatter(xcloe[0],ycloe[0], color = "blue", s = 50)    # start of end clothoid
#plt.scatter(xcloe[-1],ycloe[-1], color = "red", s = 100)  # end of end clothoid
#plt.scatter(xes[0], yes[0], color = "blue", s = 50)       # start of end straight


#-----------------------------------------------------------------------------------------------------
# INDIVIDUAL TRAJECTORIES 
#-----------------------------------------------------------------------------------------------------

#plt.scatter(xss,yss,color = "orange", s = 1)
#plt.scatter(xclos,yclos, color = "black", s = 1)
#plt.scatter(xrl,yrl, color = "orange", s = 1)
#plt.scatter(xclom, yclom, color = "red", s = 1)
#plt.scatter(xll,yll, color = "orange", s = 1)
#plt.scatter(xcloe,ycloe, color = "black", s = 1)
#plt.scatter(xes,yes,color = "orange", s = 1)


#-----------------------------------------------------------------------------------------------------
# FINAL TRAJECTORY ASSEMBLY + PLOTTING 
#-----------------------------------------------------------------------------------------------------

# total trajectory length
length_traj = length_ss + length_clo_s + length_rl + length_clo_m + length_ll + length_clo_e + length_es
print(f"Total distance: {length_traj} meters")

# removing last point of singular parts so points do not overlap
xss = xss[:-1]
xclos = xclos[:-1]
xclom = xclom[:-1]
xll = xll[:-1]
xcloe = xcloe[:-1]
yss = yss[:-1]
yclos = yclos[:-1]
yclom = yclom[:-1]
yll = yll[:-1]
ycloe = ycloe[:-1]


# concatenating all the parts forming the trajectory
final_traj_x = np.concatenate((xss, xclos, xrl, xclom, xll, xcloe, xes))
final_traj_y = np.concatenate((yss, yclos, yrl, yclom, yll, ycloe, yes))

final_curv = np.concatenate((curv_ss, curv_clos, curv_rl, curv_clom, curv_ll, curv_cloe, curv_es))

final_bdr = -np.concatenate((bdr_ss, bdr_clos, bdr_rl, bdr_clom, bdr_ll, bdr_cloe, bdr_es))
final_bdl = np.concatenate((bdl_ss, bdl_clos, bdl_rl, bdl_clom, bdl_ll, bdl_cloe, bdl_es))

final_vel_profile = np.concatenate((vel_ss, vel_clos, vel_rl1, vel_rl2, vel_clom, vel_ll1, vel_ll2, vel_cloe, vel_es))

colors = np.linspace(0,1,len(final_traj_x))
plt.scatter(final_traj_x, final_traj_y, c = colors, cmap = "plasma", s = 0.5)

# print(len(final_traj_x))
# print(len(final_traj_y))
# print(len(final_bdr))
# print(len(final_bdl))
# print(len(final_vel_profile))

# flipping the y coordinates for the csv (left direction is positive y, up direction is positive x)
final_traj_x = -final_traj_x

# creating the csv
df = pd.DataFrame({
    "x": final_traj_y,
    "y": final_traj_x,
    "curvature": final_curv,
    "boundary distance left": final_bdl,
    "boundary distance right": final_bdr,
    "velocity": final_vel_profile
})
df.to_csv("skidpad_trajectory.csv", index = False)

# cones
df = pd.read_csv("SkidpadCones.csv")
color_cones = df.iloc[:,0].tolist()
x_cones = df.iloc[:,2].tolist()
y_cones = df.iloc[:,1].tolist()
for i in range(len(x_cones)):
    x_cones[i] *= -1
plt.scatter(x_cones,y_cones, color=color_cones, s = 5)

# traj from last year
# dft = pd.read_csv("SkidpadTraj.csv")
# x_t = dft.iloc[:,1].tolist()
# y_t = dft.iloc[:,0].tolist()
# plt.scatter(x_t,y_t, s = 0.5)

# graph needs to look nice
ax.set_xlim(-23,23)
ax.set_ylim(0,22 + start_distance + end_distance)
ax.set_aspect("equal")

# graphs to see the curvature, velocity profile or boundary distances

# curvature graph
# plt.figure()
# x = [i for i in range(final_curv.size)]
# plt.scatter(x, final_curv, s = 1)

# vel_profile_graph
plt.figure()
x = [i for i in range(final_vel_profile.size)]
plt.scatter(x, final_vel_profile, s = 1)

# boundary distances graphs
# plt.figure()
# x = [i for i in range(len(final_bdr))]
# plt.scatter(x, final_bdr, s = 1)

# plt.figure()
# x = [i for i in range(len(final_bdl))]
# plt.scatter(x, final_bdl, s = 1)

plt.show()