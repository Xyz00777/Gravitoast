
import socket
import struct
import sys

HOST = "192.168.8.8"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 3490

def read_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data.extend(chunk)
    return bytes(data)

try:
    with socket.create_connection((HOST, PORT), timeout=10) as sock:
        print(f"Connected to {HOST}:{PORT}")

        # Consume the human-readable welcome message
        welcome = bytearray()
        while not welcome.endswith(b"> "):
            welcome.extend(read_exact(sock, 1))
            if len(welcome) > 4096:
                raise ValueError("Unexpected welcome message")

        # Activate the binary bot protocol
        sock.sendall(b"b 9\n")

        # First message: own player ID
        msg_type, player_id = struct.unpack(
            "<II", read_exact(sock, 8)
        )

        if msg_type != 1:
            raise ValueError(
                f"Unexpected initial message: {msg_type}"
            )

        print(f"Bot registered, player ID: {player_id}")

        # Inspect the next message type
        next_type = struct.unpack(
            "<I", read_exact(sock, 4)
        )[0]

        if next_type == 9:
            count, record_size = struct.unpack(
                "<II", read_exact(sock, 8)
            )
            print("PLANET INFORMATION: ENABLED")
            print(f"Number of planets: {count}")
            print(f"Bytes per planet: {record_size}")

        elif next_type == 3:
            print("PLANET INFORMATION: DISABLED")
            print("Server is sending player positions instead.")

        else:
            print(f"Unexpected message type: {next_type}")
            print("Could not determine server setting.")

except (OSError, ValueError, ConnectionError) as e:
    print(f"Test failed: {e}")
