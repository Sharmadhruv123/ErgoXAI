# Posture Feature Engineering Documentation

> **Disclaimer:** All measurements documented here are geometric approximations computed from normalized 2D/pseudo-3D MediaPipe Pose landmarks. They are intended solely for ergonomic awareness and educational analysis, **not** clinical or medical diagnosis.

---

## 1. MediaPipe Landmarks Used

| Landmark | Index | Role |
|---|---:|---|
| Nose | `0` | Head center / horizontal & depth offset |
| Left / Right Eye | `2`, `5` | Reference facial orientation |
| Left / Right Ear | `7`, `8` | Ear midpoint (`ear_mid`) for neck inclination & lateral tilt |
| Left / Right Shoulder | `11`, `12` | Shoulder midpoint (`sh_mid`), shoulder width, roll, arm origin |
| Left / Right Elbow | `13`, `14` | Shoulder elevation & elbow flexion angles |
| Left / Right Wrist | `15`, `16` | Hand/arm movement velocity & symmetry |
| Left / Right Hip | `23`, `24` | Hip midpoint (`hip_mid`), torso base, hip alignment |
| Left / Right Knee | `25`, `26` | Sitting vs standing vertical hip-to-knee drop |

All coordinates `(x, y, z)` are normalized by image dimensions (`x, y in [0, 1]`, `+y` downward; `z` relative depth with negative values closer to the camera).

Scale references:
- `shoulder_width = max(||L_shoulder - R_shoulder||_2, 0.05)`
- `torso_height = max(||sh_mid - hip_mid||_2, 0.05)`
- `hip_width = max(||L_hip - R_hip||_2, 0.05)`

---

## 2. Feature Definitions and Formulas (26 Features)

### A. Head Position & Displacement
1. `head_x_offset_norm = (nose.x - sh_mid.x) / shoulder_width`
2. `head_y_offset_norm = (sh_mid.y - nose.y) / torso_height` (positive when head is above shoulders)
3. `head_z_forward_norm = (sh_mid.z - nose.z) / shoulder_width` (positive when nose projects forward toward camera)
4. `head_to_shoulder_v_dist = (sh_mid.y - ear_mid.y) / torso_height`
5. `head_to_shoulder_h_dist = |nose.x - sh_mid.x| / shoulder_width`

### B. Neck Inclination & Tilt
6. `neck_inclination_deg`: Angle between the 3D-projected neck vector `(hypot(ear_mid.x - sh_mid.x, ear_mid.z - sh_mid.z), ear_mid.y - sh_mid.y)` and the upward vertical axis `(0, -1)`:
   $$\theta_{\text{neck}} = \arccos\left(\frac{-(ear\_mid_y - sh\_mid_y)}{\sqrt{\Delta x^2 + \Delta z^2 + \Delta y^2 + \epsilon}}\right) \times \frac{180}{\pi}$$
7. `neck_lateral_tilt_deg = atan2(r_ear.y - l_ear.y, |r_ear.x - l_ear.x|) * 180 / pi`

### C. Shoulder Alignment & Upper-Limb Angles
8. `shoulder_alignment_diff = |l_sh.y - r_sh.y| / shoulder_width`
9. `shoulder_roll_deg = atan2(r_sh.y - l_sh.y, |r_sh.x - l_sh.x|) * 180 / pi`
10. `left_shoulder_angle_deg`: Interior angle $\angle(\text{L\_hip}, \text{L\_shoulder}, \text{L\_elbow})$
11. `right_shoulder_angle_deg`: Interior angle $\angle(\text{R\_hip}, \text{R\_shoulder}, \text{R\_elbow})$
12. `left_elbow_angle_deg`: Interior angle $\angle(\text{L\_shoulder}, \text{L\_elbow}, \text{L\_wrist})$
13. `right_elbow_angle_deg`: Interior angle $\angle(\text{R\_shoulder}, \text{R\_elbow}, \text{R\_wrist})$

### D. Torso Inclination & Hip Alignment
14. `torso_inclination_deg`: Angle of `(hypot(sh_mid.x - hip_mid.x, sh_mid.z - hip_mid.z), sh_mid.y - hip_mid.y)` from upward vertical `(0, -1)`.
15. `torso_forward_lean_z = (hip_mid.z - sh_mid.z) / torso_height`
16. `hip_alignment_diff = |l_hip.y - r_hip.y| / hip_width`
17. `hip_roll_deg = atan2(r_hip.y - l_hip.y, |r_hip.x - l_hip.x|) * 180 / pi`
18. `hip_knee_vertical_ratio = (knee_mid.y - hip_mid.y) / torso_height` (helps separate sitting vs standing)

### E. Body Symmetry & Scale Context
19. `body_symmetry_score = clip(1 - 0.25 * (shoulder_alignment_diff + hip_alignment_diff + |l_arm_dist - r_arm_dist| + |l_sh_span - r_sh_span|), 0, 1)`
20. `torso_height_norm` and `shoulder_width_norm`: Normalized body scale indicators.

### F. Movement Velocity & Temporal Posture Changes
21. `wrist_velocity`: Mean frame-to-frame wrist displacement normalized by `shoulder_width` and elapsed time `dt` ($\text{widths/sec}$).
22. `upper_body_velocity`: L2 velocity of `[nose, shoulders, elbows, wrists]` normalized by `shoulder_width * dt`.
23. `neck_inclination_delta = |neck_inclination_deg[t] - neck_inclination_deg[t-1]|`
24. `torso_inclination_delta = |torso_inclination_deg[t] - torso_inclination_deg[t-1]|`
25. `posture_variability_std = 0.5 * (std(neck_history) + std(torso_history))` over the sliding window (`N = 15` frames).
