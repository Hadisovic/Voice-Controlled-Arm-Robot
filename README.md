<div align="center">
  <h1>🤖 Niryo Medical Vacuum Assistant</h1>
  <p><i>A unified, multi-modal control system for the Niryo Ned2 Robotic Arm</i></p>

  [![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
  [![Niryo](https://img.shields.io/badge/PyNiryo-Supported-orange.svg)](https://docs.niryo.com/dev/pyniryo/v1.1.2/en/index.html)
  [![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-yellow.svg)](https://ultralytics.com/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
</div>

<br />

## 🌟 Overview
The **Medical Vacuum Assistant** is an advanced robotic control architecture built for the **Niryo Ned2**. It integrates real-time computer vision, voice commands, and Xbox controller support to orchestrate a versatile medical assistance robot. With a focus on safety and robust object handling via a vacuum pump, the arm seamlessly navigates workspaces to pick, hover, and place various objects, from basic shapes to simulated medical tools.

## ✨ Features

### 🎙️ Multi-Modal Input
* **Voice Control:** Speak natural commands like *"Pick red circle"* or *"Scalpel"* to trigger complex routines. Integrates a wake-word system (*"Hello"*).
* **Xbox Gamepad:** Full manual jogging and routine triggering. Switch between operational modes on the fly using the bumpers.

### 👁️ Advanced Vision
* **Basic Shapes:** Employs the native Niryo Vision API to detect colored circles and squares across the workspace.
* **YOLO Object Detection:** Harnesses Ultralytics YOLO to intelligently identify and grasp complex medical objects (e.g., bottles, scissors, scalpels) with fine-tuned confidence thresholds and dynamic offset grasping.

### 🏥 Specialized Workzones
* **Medical Zone 2:** Hardcoded kinematic trajectories for secure, camera-less retrieval of sensitive items (vitamins, drugs) from fixed lockers.
* **Hover Waypoints:** Automatically paths through safe `CONVEYOR_JOINTS` prior to any placement to prevent collisions and object dragging.

### 🛡️ Safety First
* **Emergency Home:** A global interrupt (triggered by the Xbox `Y` button or voice command) instantly aborts the current routine, dumps vacuum pressure, ascends the arm, and returns to the home position safely.
* **Auto-Collision Clearing:** Automatically acknowledges and recovers from minor physical knocks.

## 🛠️ Requirements
* **Hardware:** Niryo Ned2 Robotic Arm, Vacuum Pump accessory, standard USB WebCam, Xbox Controller (optional but recommended).
* **Software/Libraries:**
  * `pyniryo`
  * `opencv-python` (`cv2`)
  * `speech_recognition`
  * `ultralytics` (for YOLO functionality)
  * `pygame` (for Xbox controller support)
  * `numpy`

## 🚀 Getting Started

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Hadisovic/Medical-Vacuum-System.git
   cd Medical-Vacuum-System
   ```
2. **Install Dependencies:**
   Ensure you have the required Python packages installed:
   ```bash
   pip install pyniryo opencv-python SpeechRecognition ultralytics pygame numpy
   ```
3. **Configure Workspace:**
   Ensure your Niryo workspace is configured correctly (default expects `bundle_workspace`).
4. **Run the System:**
   Execute the main script:
   ```bash
   python MEDICAL_VACUUM_SYSTEM.py
   ```
   *Follow the on-screen prompts to select your robot's IP (Simulation, Hotspot, or Ethernet).*

## 🎮 Xbox Controls Cheat Sheet
| Button | Action |
| :--- | :--- |
| **RB** | Cycle Modes (Circles ➔ Squares ➔ Med Zone 2 ➔ Med Workspace) |
| **LB** | Greeting Nod |
| **X / A / B** | Pick object (context-dependent on current mode) |
| **Y** | ⚡ **EMERGENCY HOME / ABORT** |
| **Back** | Switch to Voice Control Mode |
| **RT / LT** | Manual Vacuum Suck / Release |
| **D-Pad / Sticks** | Smooth Manual Jogging |

---
<div align="center">
  <i>Developed for Advanced Robotics Control and Medical Assistance Automation.</i>
</div>

