# Step 6: onto the phone

1. `.venv\Scripts\python -m export.merge NAME` makes `models/CAT-NAME.Q4_K_M.gguf` from the adapter in `models/NAME`.
   It merges the adapter into CAT, converts with the app's llama.cpp, fixes the tokenizer label (without it CAT
   gets badly split text) and shrinks the file.
2. Also try `--kind Q4_0`, to compare speed on the phone.
3. Score the GGUF itself with `scoring/score.py`, not the unquantized model.
4. Put it in `<Mihon folder>/models/` and remove the other `.gguf`: the app takes the first one it finds.

Check: the app applies the model's chat template through llama.cpp. If the log says
`unknown chat template`, the C++ needs changing before this model can run.
