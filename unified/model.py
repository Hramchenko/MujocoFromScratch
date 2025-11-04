# ====== длина звеньев (равные) ======
L = 0.28  # м, одинаково для плеча и предплечья

# ===================== MJCF =====================
MJCF = f"""
<mujoco model="arm_3dof_touch_cube">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4">
    <flag clampctrl="enable" multiccd="enable"/>  
  </option>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="6 6" reflectance="0.2"/>
    <material name="mat_link" rgba="0.1 0.6 0.9 1"/>
    <material name="mat_eef"  rgba="0.9 0.4 0.1 1"/>
    <material name="mat_cube" rgba="0.2 0.8 0.3 1"/>
    <!-- для пальцев -->
    <material name="mat_fing" rgba="0.95 0.95 0.2 1"/>    
  </asset>

  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" material="mat_floor" pos="0 0 0"
      friction="0.6 0.004 0.001" condim="6"/>

    <!-- БАЗА: 2 DoF (yaw + pitch) в одном теле -->
    <body name="base" pos="0 0 0.05">
      <joint name="j_yaw"   type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1"/>
      <joint name="j_pitch" type="hinge" axis="0 1 0" range="-2.2 2.2"   damping="1"/>

      <!-- Звено 1: длина L -->
      <geom name="link1" type="capsule" fromto="0 0 0 {L} 0 0" size="0.03" material="mat_link"/>

      <!-- Локоть + Звено 2 (тоже длиной L) -->
      <body name="elbow" pos="{L} 0 0">
        <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.7"/>
        <geom name="link2" type="capsule" fromto="0 0 0 {L} 0 0" size="0.028" material="mat_link"/>

        <!-- Энд-эффектор + U-схват (идентично pick_place_3dof_gripper_v1.py) -->
        <body name="eef" pos="{L} 0 0">
          <!-- «ладонь» и референсный сайт -->
          <geom name="eef_ball" type="sphere" size="0.022" material="mat_eef" contype="1" conaffinity="1"/>
          <geom name="palm"     type="box"    size="0.040 0.015 0.012" pos="0.055 0 -0.010" material="mat_fing"
                 contype="1" conaffinity="1" friction="0.1 0 0" />
          <site name="eef_site" pos="0.115 0 0" size="0.006" rgba="1 1 1 0.12"/>

          <!-- Левая створка "U": шарнир вокруг +Z -->
          <body name="finger_left" pos="0.050  0.040 0">
            <joint name="j_finger_l" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_l_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="6" contype="1" conaffinity="1"/>
            <geom name="fing_l_tip" type="box" size="0.035 0.008 0.010" pos="0.090 0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.6 0.01 0.002" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" condim="6" conaffinity="1"/>
            <site name="fing_l_tip_site" pos="0.115 0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>

          <!-- Правая створка "U": зеркально -->
          <body name="finger_right" pos="0.050 -0.040 0">
            <joint name="j_finger_r" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_r_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="6" contype="1" conaffinity="1"/>
            <geom name="fing_r_tip" type="box" size="0.035 0.008 0.010" pos="0.090 -0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.6 0.01 0.002" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" condim="6" conaffinity="1"/>
            <site name="fing_r_tip_site" pos="0.115 -0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>
        </body>
      </body>
    </body>

    <!-- Свободный куб -->
    <body name="cube" pos="0.4 0 0.05">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.03 0.03 0.03" material="mat_cube" mass="0.1"
             friction="0.4 0.004 0.0008" condim="6"
      solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
    </body>
  </worldbody>

  <!-- РАННИЕ контакты между створками (без взаимного «проезда») -->
  <contact>
    <pair geom1="fing_l_tip" geom2="fing_r_tip"
          margin="0.003" condim="4"
          solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="fing_l_leg" geom2="fing_r_leg"
          margin="0.003" condim="4"
          solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
  </contact>

  <!-- Симметрия створок: q_l = - q_r (относительно qpos0) -->
  <equality>
    <joint joint1="j_finger_l" joint2="j_finger_r" polycoef="0 -1 0 0 0"/>
  </equality>  

  <sensor>
    <jointactuatorfrc name="tau_yaw"   joint="j_yaw"/>
    <jointactuatorfrc name="tau_pitch" joint="j_pitch"/>
    <jointactuatorfrc name="tau_elbow" joint="j_elbow"/>
    <jointactuatorfrc name="tau_grip"  joint="j_finger_l"/>
  </sensor>  

  <actuator>
    <!-- Позиционные сервоактуаторы: ctrl = целевой угол (рад) -->
    <position name="a_yaw"   joint="j_yaw"   kp="220" forcelimited="true" forcerange="-10 10" />
    <position name="a_pitch" joint="j_pitch" kp="220" forcelimited="true" forcerange="-10 10" />
    <position name="a_elbow" joint="j_elbow" kp="220" forcelimited="true" forcerange="-10 10"/>
    <!-- Привод схвата: одна створка, вторая зеркалится через <equality/joint> -->
    <position name="a_grip"  joint="j_finger_l" kp="120" ctrllimited="true" ctrlrange="-0.45 0.45" forcelimited="true" forcerange="-10 10"/>
  </actuator>
</mujoco>
"""