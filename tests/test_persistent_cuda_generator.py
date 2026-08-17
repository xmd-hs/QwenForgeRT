import io
import threading

from aicraft.generation import GenerationConfig
from aicraft.persistent_cuda_generator import PersistentCudaQwenGenerator


class Worker:
    def __init__(self, responses):
        self.stdin = io.StringIO(); self.stdout = io.StringIO("".join(responses)); self.stderr = io.StringIO()
        self.terminated = False
    def poll(self): return -1 if self.terminated else None
    def terminate(self): self.terminated = True
    def wait(self, timeout=None): return -1


def test_persistent_worker_is_reused_and_parses_usage(monkeypatch, tmp_path):
    executable=tmp_path/"worker.exe";executable.write_bytes(b"");model=tmp_path/"model";model.mkdir();(model/"config.json").write_text("{}")
    worker=Worker(["READY\n", "OK\tone\t3\t2\tstop\t0\t10,11\t206f6b\n", "OK\ttwo\t17\t1\tlength\t16\t12\t21\n"]); starts=[]
    monkeypatch.setattr("aicraft.persistent_cuda_generator.subprocess.Popen", lambda command, **kwargs: starts.append(command) or worker)
    generator=PersistentCudaQwenGenerator(model,executable)
    assert generator.generate("prompt",GenerationConfig(request_id="one",stop=("x",))) == " ok"
    assert generator.usage()=={"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}
    assert generator.finish_reason()=="stop"
    assert generator.generate("again",GenerationConfig(request_id="two")) == "!"
    assert generator.prefix_tokens()==16
    assert len(starts)==1
    sent=worker.stdin.getvalue().splitlines();assert len(sent)==2
    assert sent[0].split("\t")[2:10] == ["16","0.0","0","1.0","1.0","0.0","0.0","0"]


def test_persistent_worker_error_response(monkeypatch, tmp_path):
    import pytest
    executable=tmp_path/"worker.exe";executable.write_bytes(b"");model=tmp_path/"model";model.mkdir();(model/"config.json").write_text("{}")
    worker=Worker(["READY\n", "ERR\tbad\t6261642072657175657374\n"])
    monkeypatch.setattr("aicraft.persistent_cuda_generator.subprocess.Popen", lambda *args, **kwargs: worker)
    with pytest.raises(RuntimeError,match="bad request"):
        PersistentCudaQwenGenerator(model,executable).generate("prompt",GenerationConfig(request_id="bad"))


def test_cancel_writes_request_scoped_command(monkeypatch, tmp_path):
    import queue
    executable=tmp_path/"worker.exe";executable.write_bytes(b"");model=tmp_path/"model";model.mkdir();(model/"config.json").write_text("{}")

    worker=Worker(["READY\n"]);monkeypatch.setattr("aicraft.persistent_cuda_generator.subprocess.Popen",lambda *args,**kwargs:worker)
    generator=PersistentCudaQwenGenerator(model,executable);generator._start_worker()
    generator._pending["cancel-me"] = queue.Queue()
    assert generator.cancel("cancel-me") is True
    assert worker.stdin.getvalue() == "CANCEL\tcancel-me\n"


def test_close_disables_persistent_worker(monkeypatch, tmp_path):
    import pytest
    executable=tmp_path/"worker.exe";executable.write_bytes(b"");model=tmp_path/"model";model.mkdir();(model/"config.json").write_text("{}")
    worker=Worker(["READY\n"]);monkeypatch.setattr("aicraft.persistent_cuda_generator.subprocess.Popen",lambda *args,**kwargs:worker)
    generator=PersistentCudaQwenGenerator(model,executable);generator._start_worker();generator.close()
    assert worker.terminated is True
    with pytest.raises(RuntimeError,match="closed"):generator._start_worker()


def test_concurrent_responses_are_routed_by_request_id(monkeypatch, tmp_path):
    executable=tmp_path/"worker.exe";executable.write_bytes(b"");model=tmp_path/"model";model.mkdir();(model/"config.json").write_text("{}")
    worker=Worker(["READY\n", "OK\tshort\t1\t1\tlength\t0\t1\t42\n", "OK\tlong\t1\t2\tlength\t0\t1,2\t4141\n"])
    monkeypatch.setattr("aicraft.persistent_cuda_generator.subprocess.Popen",lambda *args,**kwargs:worker)
    generator=PersistentCudaQwenGenerator(model,executable);results={}
    def run(name, prompt, tokens):
        results[name]=generator.generate(prompt,GenerationConfig(max_new_tokens=tokens,request_id=name))
    threads=[threading.Thread(target=run,args=("long","a",2)),threading.Thread(target=run,args=("short","b",1))]
    for thread in threads:thread.start()
    for thread in threads:thread.join()
    assert results=={"long":"AA","short":"B"}
    assert len(worker.stdin.getvalue().splitlines())==2
