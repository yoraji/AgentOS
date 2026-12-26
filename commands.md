inside powershell (to test the Research Agent ) :
.venv-win\Scripts\python.exe -m app.cli "Why does sleep improve memory?" --research-only

generate the reel 
.venv-win\Scripts\python.exe -m app.cli "topic" --reel

run the control-center :
.venv-win\Scripts\python.exe -m app.cli --control-center --port 8080   # use a different port
