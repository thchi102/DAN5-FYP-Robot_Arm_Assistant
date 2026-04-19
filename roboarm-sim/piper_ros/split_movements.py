import json
import os

MOVEMENT_FILE = 'movement.json'

def split_movements():
    if not os.path.exists(MOVEMENT_FILE):
        print(f"File {MOVEMENT_FILE} not found.")
        return

    try:
        with open(MOVEMENT_FILE, 'r') as f:
            movements = json.load(f)

        print(f"Found movements: {list(movements.keys())}")

        for key, data in movements.items():
            filename = f"{key}.json"
            with open(filename, 'w') as f:
                json.dump(data, f, indent=4)
            print(f"Created {filename}")

    except Exception as e:
        print(f"Error processing movement file: {e}")

if __name__ == '__main__':
    split_movements()

