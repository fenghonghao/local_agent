import queue
import base64
import io
from jupyter_client.manager import KernelManager
from PIL import Image

class CodeExecutor:
    def __init__(self):
        try:
            self.km = KernelManager(kernel_name='python3')
            self.client = None
        except Exception as e:
            print(f"Faild to load KernelManager: {e}")

    def start(self):
        if self.km.is_alive():
            print("Kernel is already running")
            return
        
        print("Starting Python Kernel...")
        self.km.start_kernel()
        self.client = self.km.client()
        self.client.start_channels()
        self.client.wait_for_ready()
        print("Kernel started.")

    def restart(self):
        print("Restarting kernel...")
        try:
            if self.client is not None:
                self.client.stop_channels()
        except Exception as e:
            print(f"Warning: Failed to stop old channels: {e}")
        finally:
            self.km.restart_kernel()
            self.client = self.km.client()
            self.client.start_channels()
            self.client.wait_for_ready()
            print("Kernel restarted.")

    def shutdown(self):
        if not self.km.is_alive():
            print("Kernel is not running.")
            return
        print("Shutting down kernel...")
        try:
            if self.client is not None:
                self.client.stop_channels()
        except Exception as e:
            print(f"Warning: Failed to stop old channels: {e}")
        finally:
            self.client = None
            self.km.shutdown_kernel()
            print("Kernel shut down.")

    def execute(self, code):
        """
        执行代码并返回执行结果列表。
        列表项格式：
        - 文本: {"type": "text", "content": "..."}
        - 图片: {"type": "image", "base64": "..."}
        """
        if self.client is None:
            return [{"type": "text", "content": "Error: Kernel is not running. Please use [START_KERNEL] to start it first."}]
        
        # 发送执行请求, 内联matplotlib
        msg_id = self.client.execute("%matplotlib inline\n" + code)

        outputs = []

        while True:
            try:
                # 获取 IOPub 消息 (非阻塞模式，带超时)
                msg = self.client.get_iopub_msg(timeout=10)
                
                # 检查消息是否属于当前执行请求
                if msg['parent_header'].get('msg_id') != msg_id:
                    continue
                
                msg_type = msg['msg_type']
                content = msg['content']

                # 1. 处理文本流 (print 输出)
                if msg_type == 'stream':
                    text = content['text']
                    print(text, end='') # 实时打印到控制台
                    outputs.append({"type": "text", "content": text})

                # 2. 处理执行结果 (最后一行表达式的值)
                elif msg_type == 'execute_result':
                    data = content['data']
                    if 'text/plain' in data:
                        text = f"Result: {data['text/plain']}\n"
                        print(text, end='')
                        outputs.append({"type": "text", "content": text})
                    self._handle_image(data, outputs)

                # 3. 处理显示数据 (matplotlib 图片等)
                elif msg_type == 'display_data':
                    data = content['data']
                    self._handle_image(data, outputs)
                    if 'text/plain' in data:
                        # 有些 display_data 也有文本描述，视情况添加
                        pass

                # 4. 处理错误
                elif msg_type == 'error':
                    traceback = '\n'.join(content['traceback'])
                    print(f"\nError:\n{traceback}")
                    outputs.append({"type": "text", "content": f"\nError:\n{traceback}"})

                # 5. 检查执行状态
                elif msg_type == 'status':
                    if content['execution_state'] == 'idle':
                        break
            
            except queue.Empty:
                break
            except KeyboardInterrupt:
                self.km.interrupt_kernel()
                print("\nKernel interrupted.")
                outputs.append({"type": "text", "content": "\nKernel interrupted by user."})
                break

        return outputs

    def _handle_image(self, data, outputs):
        """检查数据中是否有图片，显示并添加到输出列表"""
        if 'image/png' in data:
            try:
                b64_data = data['image/png']
                img_data = base64.b64decode(b64_data)
                image = Image.open(io.BytesIO(img_data))
                print("\n[Image captured, opening...]")
                image.show() # 调用系统默认查看器
                
                # 添加到输出列表供 LLM 使用
                outputs.append({"type": "image", "base64": b64_data})
            except Exception as e:
                print(f"Failed to show image: {e}")

