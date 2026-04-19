import socket
import sys

# Create a socket
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

# Connect to the server
server_address = ('localhost', 8080)
print(f"Connecting to {server_address[0]} port {server_address[1]}")

try:
    sock.connect(server_address)
    
    # Send data
    message = "wave_hello"
    print(f"Sending: {message}")
    sock.sendall(message.encode())
    
    # Receive response
    data = sock.recv(1024)
    print(f"Received: {data.decode()}")

except Exception as e:
    print(f"Error: {e}")
finally:
    print("Closing socket")
    sock.close()
