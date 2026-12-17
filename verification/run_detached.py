"""Start a Git Bash command outside the VS Code / Claude Code process tree so closing them does not stop it.
usage: run_detached.py LOG_FILE SCRIPT [ARGS...]   (prints the bash PID; stop it with: taskkill /PID <pid> /T /F)"""
import subprocess, sys
log, *cmd = sys.argv[1:]
flags = (subprocess.CREATE_BREAKAWAY_FROM_JOB | subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
with open(log, "ab") as out:
    p = subprocess.Popen([r"C:\Program Files\Git\bin\bash.exe", *cmd], stdin=subprocess.DEVNULL, stdout=out,
                         stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
print(p.pid)
