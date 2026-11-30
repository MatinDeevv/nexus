#!/usr/bin/env python3
import argparse
import curses
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import textwrap
import threading

ROOT = Path(__file__).resolve().parent
USER = "<|message_user|><|content_text|>"
MODEL = "<|message_model|>"
END = "<|end_message|>"
STOP = "<|content_model_end_sampling|>"
THINK = "<|content_thinking|>"
TEXT = "<|content_text|>"


def prompt(history, message):
    parts = ["<|message_system|><|content_text|>Thinking effort level: 0.99" + END]
    for question, answer in history:
        parts.extend((USER, question, END, answer))
    parts.extend((USER, message, END))
    return "".join(parts)


def visible(raw):
    return (raw.replace(MODEL, "").replace(THINK, "\n[Thinking]\n")
            .replace(TEXT, "\n").replace(END, "\n").replace(STOP, "").strip())


def run(screen, args):
    screen.keypad(True)
    screen.timeout(40)
    curses.curs_set(0)
    history, transcript = [], []
    events = queue.Queue()
    draft, answer, question, status = "", "", "", "Ready"
    proc, epoch, scroll = None, 0, 0

    def start(message):
        err = tempfile.TemporaryFile()
        execution = ["--apex-graph", "--apex-legacy-down"] if args.legacy else ["--apex-fast"]
        command = [str(ROOT/"target/release/hydra_apex"), str(args.model),
                   "--tokenizer", str(ROOT/"assets/inkling-tokenizer.json"),
                   *execution, "--apex-core-passes", "3",
                   "--stream", "--ctx", str(args.ctx), "--n", "max", "--temp", "1",
                   "--min-p", "0", "--text", prompt(history, message)]
        try:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err,
                                     env={**os.environ,"HYDRA_APEX_GROUPS":"2"})
        except OSError:
            err.close()
            raise
        tag = epoch

        def read():
            import codecs
            decoder = codecs.getincrementaldecoder("utf-8")()
            with child.stdout, err:
                while chunk := child.stdout.read1(4096):
                    events.put((tag, "text", decoder.decode(chunk)))
                events.put((tag, "text", decoder.decode(b"", final=True)))
                code = child.wait()
                err.seek(0)
                lines = err.read().decode(errors="replace").strip().splitlines()
                events.put((tag, "done", (code, lines[-1] if lines else "")))
        threading.Thread(target=read, daemon=True).start()
        return child

    def stop():
        nonlocal proc, epoch
        epoch += 1
        if proc is not None:
            proc.kill()
            proc.wait()
            proc = None

    try:
        while True:
            while not events.empty():
                tag, kind, data = events.get_nowait()
                if tag != epoch:
                    continue
                if kind == "text":
                    answer += data
                else:
                    proc = None
                    code, detail = data
                    if code == 0 and answer.rstrip().endswith(STOP):
                        history.append((question, answer.rstrip()))
                        status = "Ready"
                    elif code == 0:
                        status = "Context limit reached · /new starts fresh"
                    else:
                        status = detail or "Inference failed"
                    transcript.append("Inkling  " + visible(answer))
                    answer = ""
            h,w = screen.getmaxyx()
            width = max(1,w-2)
            rows = []
            for entry in transcript + (["Inkling  "+visible(answer)] if proc else []):
                for line in entry.split("\n"):
                    rows.extend(textwrap.wrap(line,width,replace_whitespace=False) or [""])
                rows.append("")
            height = max(0,h-5)
            scroll = min(scroll,max(0,len(rows)-height))
            screen.erase()

            def put(y,s,style=0):
                if 0 <= y < h and w > 1:
                    try:
                        screen.addnstr(y,0,s,w-1,style)
                    except curses.error:
                        pass
            put(0,f"NEXUS  /  Inkling-2-Mini    {args.ctx:,} context",curses.A_BOLD)
            end=len(rows)-scroll
            for i,line in enumerate(rows[max(0,end-height):end]):
                put(i+2,line)
            put(h-3,status,curses.A_REVERSE)
            put(h-2,"Enter send · Esc stop · PgUp/PgDn scroll · /new · /quit")
            put(h-1,"> "+draft[-max(1,w-4):]+"▏")
            screen.refresh()
            try:
                key=screen.get_wch()
            except curses.error:
                continue
            if key in (curses.KEY_PPAGE,curses.KEY_NPAGE):
                scroll=max(0,scroll+(height if key==curses.KEY_PPAGE else -height))
            elif key=="\x1b" and proc:
                stop()
                transcript.append("Inkling  "+visible(answer)+" [stopped]")
                answer,status="","Stopped · turn excluded from history"
            elif key in ("\n","\r",curses.KEY_ENTER):
                message=draft.strip()
                if message=="/quit":
                    break
                if message=="/new":
                    stop()
                    history.clear()
                    transcript.clear()
                    draft,answer,status,scroll="","","Ready",0
                elif message and proc is None:
                    if "<|" in message:
                        status="Reserved model control marker in message"
                        continue
                    try:
                        proc=start(message)
                    except OSError as exc:
                        status=str(exc)
                        continue
                    question,answer,draft,status,scroll=message,"","","Generating…",0
                    transcript.append("You  "+message)
            elif key in (curses.KEY_BACKSPACE,"\x7f","\b"):
                draft=draft[:-1]
            elif isinstance(key,str) and key.isprintable():
                draft+=key
    finally:
        stop()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--ctx",type=int,default=65536)
    p.add_argument("--legacy", action="store_true", help="use the original graph kernels")
    p.add_argument("--model",type=Path,default=Path.home()/"Models/Inkling/Inkling-2-Mini-UD-IQ3_XXS.gguf")
    args=p.parse_args()
    if not 1<=args.ctx<=65536:
        p.error("--ctx must be between 1 and 65536")
    try:
        curses.wrapper(run,args)
    except KeyboardInterrupt:
        pass
