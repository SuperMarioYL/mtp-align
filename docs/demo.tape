Output assets/demo.gif
Set FontSize 15
Set Width 1100
Set Height 540
Set Padding 20
Set Theme "Dracula"

# Verify install, then run the synthetic kill-gate benchmark (GPU-free).
Type "mtp-align --version"
Enter
Sleep 2

Type "python examples/presentation-demo.py"
Enter
Sleep 6

Type "mtp-align bench --tokens 128 --tool-calls 8 --warmup 8"
Enter
Sleep 12

Type "mtp-align bench --tokens 512 --tool-calls 12 --window 4"
Enter
Sleep 18

Type "python examples/benchmark.py"
Enter
Sleep 16
