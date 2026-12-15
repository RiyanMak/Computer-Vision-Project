import subprocess
import sys

# fetch every clip in lasot_clips.txt
for line in open("lasot_clips.txt"):
    seq, start, *words = line.split()
    tags = ""
    if words[-1] == "distractor":
        tags, words = "distractor", words[:-1]
    cmd = [sys.executable, "lasot.py", "--seq", seq, "--start", start, "--prompt", " ".join(words), "--tags", tags]
    subprocess.run(cmd, check=True)
