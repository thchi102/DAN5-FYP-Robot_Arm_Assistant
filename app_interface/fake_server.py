import socket
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8082

def route_request(data: str) -> bool:
    logger.info(f"Fake server executing: {data}")
    return True

def main() -> None:
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((SERVER_HOST, SERVER_PORT))
    server_socket.listen(5)
    logger.info(f"Fake combined server listening on {SERVER_HOST}:{SERVER_PORT}")

    try:
        while True:
            client_socket, client_address = server_socket.accept()
            logger.info(f"Connection from {client_address}")
            try:
                data = client_socket.recv(1024).decode().strip()
                logger.info(f"Received: '{data}'")
                if data:
                    success = route_request(data)
                    client_socket.send(b"success" if success else b"failed")
                else:
                    client_socket.send(b"empty request")
            except Exception as exc:
                logger.error(f"Error handling client: {exc}")
                try:
                    client_socket.send(b"error")
                except Exception:
                    pass
            finally:
                client_socket.close()

    except KeyboardInterrupt:
        logger.info("Shutting down…")
    finally:
        server_socket.close()
        logger.info("Server stopped.")

if __name__ == "__main__":
    main()
