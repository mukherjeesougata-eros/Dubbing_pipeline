# CUDA_VISIBLE_DEVICES=0 /devwork/MiniConda/miniconda3/envs/dub/bin/python - <<'EOF'
# import transformers; print("transformers", transformers.__version__)   # must be 4.49.0
# import transformers.tokenization_utils as _tu
# from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _P
# if not hasattr(_tu,"PreTrainedTokenizerBase"): _tu.PreTrainedTokenizerBase=_P
# from transformers import AutoModelForSeq2SeqLM, AutoModel
# AutoModelForSeq2SeqLM.from_pretrained("ai4bharat/indictrans2-indic-indic-1B", trust_remote_code=True)
# print("Step4 IndicTrans2 OK")
# AutoModel.from_pretrained("SPRINGLab/SPRING_F5", trust_remote_code=True)
# print("Step5 SPRING_F5 OK  -> one run will work")
# EOF
--------------------------------------------------------------------------------

PY=/devwork/MiniConda/miniconda3/envs/dub/bin/python
SP=/devwork/MiniConda/miniconda3/envs/dub/lib/python3.11/site-packages

# 1) clone the fork (shallow) — your action; sandbox blocks network for me
git clone --depth 1 https://github.com/ArigalaAdarsh/SPRING_F5.git /tmp/SPRING_F5

# 2) drop the REAL f5_tts package into site-packages (bypasses the broken setup.py)
cp -r /tmp/SPRING_F5/f5_tts "$SP/"

# 3) verify it imports
$PY -c "import f5_tts; print('f5_tts OK ->', f5_tts.__file__)"

CUDA_VISIBLE_DEVICES=0 /devwork/MiniConda/miniconda3/envs/dub/bin/python -c \
"from transformers import AutoModel; AutoModel.from_pretrained('SPRINGLab/SPRING_F5', trust_remote_code=True); print('SPRING_F5 loaded OK')"
