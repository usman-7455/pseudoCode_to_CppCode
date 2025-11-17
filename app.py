import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Page config
st.set_page_config(
    page_title="Pseudo Code to C++ Generator",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load your fine-tuned GPT-2 model safely."""
    model_name = "zentom/Gpt2_finetuned"

    with st.spinner("Loading model..."):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)

            # Set pad token if missing
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # Your model is NOT quantized → normal loading
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                device_map="auto"
            )

            return model, tokenizer
        
        except Exception as e:
            st.error(f"Error loading {model_name}: {e}")
            st.warning("Falling back to base GPT-2")

            base = "gpt2"
            tokenizer = AutoTokenizer.from_pretrained(base)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                base,
                torch_dtype=torch.float32,
                device_map="auto"
            )
            return model, tokenizer


def generate_cpp(model, tokenizer, pseudo, max_length, temperature):
    """Generate C++ based on pseudo code."""
    prompt = f"Convert to C++:\n{pseudo}\nOutput:\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9,
            top_k=40,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(output[0], skip_special_tokens=True)

    if "Output:" in text:
        return text.split("Output:", 1)[1].strip()
    return text[len(prompt):].strip()


def main():
    st.title("🤖 Pseudo Code → C++ Generator")
    st.write("Automatically convert pseudo-code to C++ using a fine-tuned GPT-2 model.")

    model, tokenizer = load_model()

    st.sidebar.header("Settings")
    max_len = st.sidebar.slider("Max Output Length", 64, 1024, 512)
    temp = st.sidebar.slider("Temperature", 0.1, 1.2, 0.7)

    st.subheader("Input your pseudo code:")
    text = st.text_area("Pseudo Code", height=200)

    if st.button("Generate C++ Code"):
        if text.strip():
            with st.spinner("Thinking…"):
                try:
                    code = generate_cpp(model, tokenizer, text, max_len, temp)
                    st.subheader("Generated C++ Code:")
                    st.code(code, language="cpp")

                    st.download_button(
                        "Download",
                        code,
                        file_name="generated.cpp",
                        mime="text/plain"
                    )

                except Exception as e:
                    st.error(f"Generation error: {e}")
        else:
            st.warning("Please enter some pseudo code.")

    st.markdown("---")
    st.caption("Powered by your GPT-2 fine-tuned model 🧠")


if __name__ == "__main__":
    main()
