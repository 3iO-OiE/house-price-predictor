import gradio as gr
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Charger le modèle
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)


def plot_feature_importance():
    """Visualisation de l'importance des features"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Importance des Caractéristiques")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right')
    plt.tight_layout()
    
    path = 'plots/feature_importance.png'
    plt.savefig(path)
    plt.close()
    return path

def plot_input_summary(inputs):
    """Résumé des inputs sous forme de graphique"""
    plt.figure(figsize=(10, 6))
    plt.title("Résumé des Caractéristiques de la Maison")
    colors = sns.color_palette("husl", len(feature_names))
    plt.barh(feature_names, inputs, color=colors)
    plt.xlabel("Valeur")
    plt.tight_layout()
    
    path = 'plots/input_summary.png'
    plt.savefig(path)
    plt.close()
    return path

def plot_prediction_confidence(prediction, std):
    """Visualisation de la prédiction avec intervalle de confiance"""
    lower = prediction - 1.96 * std
    upper = prediction + 1.96 * std
    
    plt.figure(figsize=(10, 6))
    plt.title("Prédiction avec Intervalle de Confiance 95%")
    plt.barh(['Prix Prédit'], [prediction], color='steelblue', label='Prédiction')
    plt.errorbar([prediction], ['Prix Prédit'], 
                 xerr=[[prediction-lower], [upper-prediction]], 
                 fmt='o', color='red', capsize=10, 
                 label='Intervalle 95%')
    plt.xlabel("Prix ($)")
    plt.legend()
    plt.tight_layout()
    
    path = 'plots/prediction_confidence.png'
    plt.savefig(path)
    plt.close()
    return path

def predict_price(square_feet, bedrooms, bathrooms, age_years, 
                  lot_size, garage_spaces, neighborhood_score):
    """Fonction de prédiction principale"""
    
    # Préparer les inputs
    inputs = np.array([[square_feet, bedrooms, bathrooms, age_years, 
                        lot_size, garage_spaces, neighborhood_score]])
    
    # Normaliser
    inputs_scaled = scaler.transform(inputs)
    
    # Prédiction
    prediction = model.predict(inputs_scaled)[0]
    
    # Calculer l'intervalle de confiance
    tree_predictions = np.array([tree.predict(inputs_scaled)[0] 
                                  for tree in model.estimators_])
    std = np.std(tree_predictions)
    lower = prediction - 1.96 * std
    upper = prediction + 1.96 * std
    
    # Créer les visualisations
    plot1 = plot_feature_importance()
    plot2 = plot_input_summary(inputs[0])
    plot3 = plot_prediction_confidence(prediction, std)
    
    result_text = f"""
    ## Prédiction du Prix
    
    **Prix estimé: ${prediction:,.2f}**
    
    **Intervalle de confiance (95%):**
    - Minimum: ${lower:,.2f}
    - Maximum: ${upper:,.2f}
    """
    
    return result_text, plot1, plot2, plot3

# Interface Gradio
with gr.Blocks(title="Prédiction Prix Immobiliers") as demo:
    gr.Markdown("# Prédicteur de Prix Immobiliers")
    gr.Markdown("Entrez les caractéristiques de la maison pour obtenir une estimation")
    
    with gr.Row():
        with gr.Column():
            square_feet = gr.Slider(800, 4000, value=2000, label="Surface (pieds²)")
            bedrooms = gr.Slider(1, 5, value=3, step=1, label="Chambres")
            bathrooms = gr.Slider(1, 3, value=2, step=1, label="Salles de bain")
            age_years = gr.Slider(0, 50, value=10, step=1, label="Âge (années)")
            
        with gr.Column():
            lot_size = gr.Slider(2000, 10000, value=5000, label="Terrain (pieds²)")
            garage_spaces = gr.Slider(0, 2, value=1, step=1, label="Places garage")
            neighborhood_score = gr.Slider(1, 10, value=7, step=1, label="Score quartier")
            
            predict_btn = gr.Button(" Prédire le Prix", variant="primary")
    
    result = gr.Markdown()
    
    with gr.Row():
        plot1 = gr.Image(label="Importance des Features")
        plot2 = gr.Image(label="Résumé des Inputs")
    
    plot3 = gr.Image(label="Prédiction avec Confiance")
    
    predict_btn.click(
        fn=predict_price,
        inputs=[square_feet, bedrooms, bathrooms, age_years, 
                lot_size, garage_spaces, neighborhood_score],
        outputs=[result, plot1, plot2, plot3]
    )

if __name__ == "__main__":
    demo.launch()