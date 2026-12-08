"""跨机 WebRTC 接收端：从 fedora 的 aiortc 服务收视频，保存首帧。"""
import asyncio, json, sys
import aiohttp, aiortc
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.contrib.media import MediaRecorder

SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://10.88.63.227:8080"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/wc-client"
n_frames = {"video": 0}
first_frame_saved = {"done": False}

async def main():
    pc = RTCPeerConnection()

    @pc.on("track")
    async def on_track(track):
        print("TRACK RECEIVED:", track.kind, flush=True)
        if track.kind == "video":
            import av
            t0 = None
            while True:
                try:
                    frame = await track.recv()
                except Exception as e:
                    print("recv end:", type(e).__name__, e, flush=True)
                    break
                n_frames["video"] += 1
                if not first_frame_saved["done"]:
                    img = frame.to_image()
                    img.save(OUT + "-firstframe.png")
                    first_frame_saved["done"] = True
                    print(f"FIRST FRAME {frame.width}x{frame.height} pts={frame.pts} saved {OUT}-firstframe.png", flush=True)
                if n_frames["video"] >= 30:
                    print("got 30 frames, stopping", flush=True)
                    break

    @pc.on("connectionstatechange")
    async def on_state():
        print("PC STATE:", pc.connectionState, "| ICE:", pc.iceConnectionState, flush=True)

    pc.addTransceiver("video", direction="recvonly")
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    print("LOCAL SDP candidates:", [l for l in pc.localDescription.sdp.splitlines() if "candidate:" in l][:3], flush=True)

    async with aiohttp.ClientSession() as session:
        async with session.post(SERVER + "/offer", json={
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        }) as r:
            ans = await r.json()
    print("ANSWER keys:", list(ans.keys()), flush=True)
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))

    for _ in range(20):
        await asyncio.sleep(1)
        if n_frames["video"] > 0 or pc.connectionState in ("failed", "closed"):
            break
    print("SUMMARY frames=", n_frames["video"], "pc=", pc.connectionState, "ice=", pc.iceConnectionState, flush=True)
    await pc.close()

asyncio.run(main())
