import socket
import json
import random
import time
import sys
import termios
import tty

def get_key():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch

def generate_random_positions():
    # 6 arm joints + 1 gripper
    # Using small random range around 0 for safety
    # Arm joints: -0.5 to 0.5 rad (approx -28 to 28 degrees)
    positions = [random.uniform(-0.5, 0.5) for _ in range(6)]
    positions.append(random.uniform(0.0, 0.05)) # Gripper closed to slightly open
    return positions

def send_positions(positions, host='localhost', port=8082, target_name="Simulation"):
    try:
        print(f"Connecting to {target_name} ({host}:{port})...")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5) # 5 second timeout
        sock.connect((host, port))

        data = json.dumps(positions)
        # print(f"Sending: {data}")
        sock.sendall(data.encode())

        response = sock.recv(1024).decode()
        print(f"[{target_name}] Response: {response}")

        sock.close()
        return True
    except Exception as e:
        print(f"[{target_name}] Connection error: {e}")
        return False

if __name__ == "__main__":
    host = 'localhost'
    sim_port = 8082
    real_port = 8083

    # Allow arguments to override host
    if len(sys.argv) > 1:
        host = sys.argv[1]

    print(f"Starting Controller Client.")
    print(f"Simulation Server: {host}:{sim_port}")
    print(f"Real Robot Server: {host}:{real_port}")
    print("------------------------------------------------")
    print("Controls:")
    print("  [Space] : Send current angles to REAL ROBOT")
    print("  [Any other key] : Generate NEW random angles (and send to Sim)")
    print("  [Ctrl+C] : Exit")
    print("------------------------------------------------")

    try:
        while True:
            # 1. Generate and Send to Simulation
            positions = generate_random_positions()
            print(f"\nGenerated New Positions: {[f'{p:.2f}' for p in positions]}")

            send_positions(positions, host, sim_port, "Simulation")

            # 2. Wait for Input
            print("Action? (Space: Real Robot, Other: Next) > ", end='', flush=True)
            key = get_key()
            print() # Newline after character input

            if key == ' ':
                print(">> Sending to REAL ROBOT...")
                send_positions(positions, host, real_port, "Real Robot")
                # Wait a bit after sending to real robot
                time.sleep(1)
            elif key == '\x03': # Ctrl+C char
                raise KeyboardInterrupt
            else:
                print(">> Skipping Real Robot.")

    except KeyboardInterrupt:
        print("\nStopping client.")


