# Run AquaGuard (macOS)

1. Put best.pt (from your Drive folder) into the weights/ folder.
2. In Terminal, inside this folder:

   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python aquaguard_dashboard.py

3. Open http://127.0.0.1:7860

Next time only:  source .venv/bin/activate  then  python aquaguard_dashboard.py
