import json
import os

MOVEMENT_FILE = 'movement.json'

def fix_movements():
    if not os.path.exists(MOVEMENT_FILE):
        print(f"File {MOVEMENT_FILE} not found.")
        return

    try:
        with open(MOVEMENT_FILE, 'r') as f:
            movements = json.load(f)

        print(f"Loaded movements: {list(movements.keys())}")

        changed = False
        for key in movements:
            data = movements[key]
            # Check if it is a list of list of list
            if isinstance(data, list) and len(data) == 1 and isinstance(data[0], list) and len(data[0]) > 0 and isinstance(data[0][0], list):
                print(f"Fixing nesting for key: {key}")
                movements[key] = data[0]
                changed = True
            else:
                print(f"Key {key} seems fine or empty. Type: {type(data)}")
                if isinstance(data, list) and len(data) > 0:
                    print(f"  First element type: {type(data[0])}")

        if changed:
            with open(MOVEMENT_FILE, 'w') as f:
                json.dump(movements, f, indent=4)
            print(f"Fixed {MOVEMENT_FILE}")
        else:
            print(f"No changes needed for {MOVEMENT_FILE}")

    except Exception as e:
        print(f"Error processing movement file: {e}")

if __name__ == '__main__':
    fix_movements()

