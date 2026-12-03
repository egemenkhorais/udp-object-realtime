from pathlib import Path

tdir = Path("/content/udp-object-realtime/src/transport")
print("Klasör içeriği:", sorted(p.name for p in tdir.iterdir()))

# Eğer GitHub'a yanlışlıkla reciever.py olarak gittiyse adını düzelt
typo = tdir / "reciever.py"
if typo.exists() and not (tdir / "receiver.py").exists():
    typo.rename(tdir / "receiver.py")
    print("reciever.py -> receiver.py olarak düzeltildi.")

# __init__.py dosyasını güncelle
(tdir / "__init__.py").write_text(
"""from src.transport.channel import ChannelConfig, LossChannel
from src.transport.packetizer import ReassembledFrame, TilePacketizer
from src.transport.protocol import HEADER_SIZE, TilePacket, pack_packet, unpack_packet
from src.transport.receiver import ReceivedFrameEvent, UDPVideoReceiver
from src.transport.sender import UDPVideoSender

__all__ = [
    "ChannelConfig",
    "HEADER_SIZE",
    "LossChannel",
    "ReassembledFrame",
    "ReceivedFrameEvent",
    "TilePacket",
    "TilePacketizer",
    "UDPVideoReceiver",
    "UDPVideoSender",
    "pack_packet",
    "unpack_packet",
]
""",
    encoding="utf-8",
)

# Hızlı import doğrulaması
import sys
sys.path.insert(0, "/content/udp-object-realtime")
from src.transport import UDPVideoReceiver, UDPVideoSender
print("Import başarılı:", UDPVideoSender, UDPVideoReceiver)