import gradio as gr
from transformers import pipeline

# Créer un pipeline de génération de texte
generator = pipeline("text-generation", model="gpt2")  # Modèle léger pour tester

def discours(prompt):
    # Génération de texte avec le prompt fourni
    results = generator(prompt, max_length=100, do_sample=True)
    return results[0]['generated_text']

# Création de l'interface Gradio
with gr.Blocks() as demo:
    gr.Markdown("## Discours AI")
    gr.Markdown(
        "Discours is a tool for generating text based on a given prompt using a large language model."
    )
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(label="Prompt", value="Once upon a time, there was a king...")
            output = gr.Textbox(label="Generated Text")
            btn = gr.Button("Generate")
            btn.click(discours, inputs=prompt_input, outputs=output)

# Lancer l'application
demo.launch()