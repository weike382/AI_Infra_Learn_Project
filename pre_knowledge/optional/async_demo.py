import asyncio
import time
async def request(i):
    await asyncio.sleep(0.1)  # 模拟等待 I/O，并非 GPU 加速
    return i
async def main():
    start = time.perf_counter()
    result = await asyncio.gather(*(request(i) for i in range(3)))
    print(result, time.perf_counter()-start)
if __name__ == '__main__': asyncio.run(main())
