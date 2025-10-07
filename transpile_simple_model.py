#!/usr/bin/env python3

import joblib
import numpy as np
import os
import subprocess
import sys


def load_model(model_path):
    """Charge le modèle depuis un fichier joblib."""
    model = joblib.load(model_path)
    return model


def detect_model_type(model):
    """Détecte le type de modèle."""
    model_type = type(model).__name__
    if 'Logistic' in model_type:
        return 'logistic'
    elif 'Linear' in model_type:
        return 'linear'
    elif 'Tree' in model_type or 'DecisionTree' in model_type:
        return 'tree'
    else:
        return 'unknown'


def extract_coefficients(model):
    """Extrait les coefficients et l'intercept du modèle."""
    if hasattr(model, 'coef_') and hasattr(model, 'intercept_'):
        coef = model.coef_
        intercept = model.intercept_
        
        if len(coef.shape) > 1:
            coef = coef.flatten()
        if hasattr(intercept, '__len__') and len(intercept) > 0:
            intercept = intercept[0]
        
        return coef, intercept
    else:
        raise ValueError("Le modèle ne contient pas de coefficients (coef_) ou d'intercept (intercept_)")


def extract_tree_structure(model):
    """Extrait la structure d'un arbre de décision."""
    tree = model.tree_
    return {
        'n_features': tree.n_features,
        'n_outputs': tree.n_outputs,
        'feature': tree.feature,
        'threshold': tree.threshold,
        'children_left': tree.children_left,
        'children_right': tree.children_right,
        'value': tree.value
    }


def generate_tree_code_recursive(tree_data, node_id, indent=1):
    """Génère récursivement le code C pour un nœud de l'arbre."""
    indent_str = "    " * indent
    
    feature = tree_data['feature'][node_id]
    threshold = tree_data['threshold'][node_id]
    left_child = tree_data['children_left'][node_id]
    right_child = tree_data['children_right'][node_id]
    value = tree_data['value'][node_id]
    
    if left_child == right_child:
        if tree_data['n_outputs'] == 1:
            pred_value = value[0][0]
        else:
            pred_value = value[0].argmax()
        return f"{indent_str}return {pred_value:.10f};\n"
    
    code = f"{indent_str}if (features[{feature}] <= {threshold:.10f}) {{\n"
    code += generate_tree_code_recursive(tree_data, left_child, indent + 1)
    code += f"{indent_str}}} else {{\n"
    code += generate_tree_code_recursive(tree_data, right_child, indent + 1)
    code += f"{indent_str}}}\n"
    
    return code


def generate_tree_c_code(tree_data, sample_data=None):
    """Génère le code C pour un arbre de décision."""
    n_features = tree_data['n_features']
    
    c_code = """#include <stdio.h>
#include <math.h>

float prediction(float *features, int n_features) {
"""
    
    c_code += generate_tree_code_recursive(tree_data, 0, 1)
    
    c_code += """}

int main() {
    printf("=== Arbre de decision transpile en C ===\\n\\n");
    
"""
    
    if sample_data is not None:
        c_code += f"    float features[{n_features}] = {{"
        c_code += ", ".join([f"{val:.6f}" for val in sample_data])
        c_code += "};\n"
        c_code += f"    int n_features = {n_features};\n\n"
    else:
        c_code += f"    float features[{n_features}] = {{"
        c_code += ", ".join(["1.0"] * n_features)
        c_code += "};\n"
        c_code += f"    int n_features = {n_features};\n\n"
    
    c_code += """    printf("Features d'entree:\\n");
    for (int i = 0; i < n_features; i++) {
        printf("  features[%d] = %.6f\\n", i, features[i]);
    }
    printf("\\n");
    
    float result = prediction(features, n_features);
    printf("Prediction: %.6f\\n", result);
    
    return 0;
}
"""
    
    return c_code


def generate_c_code(coef, intercept, model_type, sample_data=None, tree_data=None):
    """Génère le code C pour la prédiction."""
    
    if model_type == 'tree':
        return generate_tree_c_code(tree_data, sample_data)
    
    n_features = len(coef)
    
    if model_type == 'logistic':
        c_code = """#include <stdio.h>
#include <math.h>

float sigmoid(float z) {
    return 1.0 / (1.0 + exp(-z));
}

float prediction(float *features, int n_features) {
    float z = %.10f;
    
""" % intercept
        
        for i, coef_val in enumerate(coef):
            c_code += f"    z += {coef_val:.10f} * features[{i}];\n"
        
        c_code += """    
    return sigmoid(z);
}

int predict_class(float *features, int n_features) {
    float proba = prediction(features, n_features);
    return (proba >= 0.5) ? 1 : 0;
}

int main() {
    printf("=== Regression logistique transpilee en C ===\\n\\n");
    
"""
    else:
        c_code = """#include <stdio.h>
#include <math.h>

float prediction(float *features, int n_features) {
    float result = %.10f;
    
""" % intercept
        
        for i, coef_val in enumerate(coef):
            c_code += f"    result += {coef_val:.10f} * features[{i}];\n"
        
        c_code += """    
    return result;
}

int main() {
    printf("=== Regression lineaire transpilee en C ===\\n\\n");
    
"""
    
    if sample_data is not None:
        c_code += f"    float features[{n_features}] = {{"
        c_code += ", ".join([f"{val:.6f}" for val in sample_data])
        c_code += "};\n"
        c_code += f"    int n_features = {n_features};\n\n"
    else:
        c_code += f"    float features[{n_features}] = {{"
        c_code += ", ".join(["1.0"] * n_features)
        c_code += "};\n"
        c_code += f"    int n_features = {n_features};\n\n"
    
    c_code += """    printf("Features d'entree:\\n");
    for (int i = 0; i < n_features; i++) {
        printf("  features[%d] = %.6f\\n", i, features[i]);
    }
    printf("\\n");
    
    float result = prediction(features, n_features);
    printf("Prediction: %.6f\\n", result);
"""
    
    if model_type == 'logistic':
        c_code += """    
    int classe = predict_class(features, n_features);
    printf("Classe predite: %d\\n", classe);
"""
    
    c_code += """    
    return 0;
}
"""
    
    return c_code


def save_c_code(c_code, output_path):
    """Sauvegarde le code C dans un fichier."""
    with open(output_path, 'w') as f:
        f.write(c_code)


def compile_c_code(c_file_path, output_executable=None):
    """Compile le fichier C généré."""
    if output_executable is None:
        output_executable = c_file_path.replace('.c', '')
    
    compile_cmd = f"gcc -o {output_executable} {c_file_path} -lm"
    
    try:
        result = subprocess.run(compile_cmd, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            return True, output_executable
        else:
            print(f"Erreur de compilation:")
            print(result.stderr)
            return False, None
    except Exception as e:
        print(f"Erreur lors de la compilation: {e}")
        print(f"Commande: {compile_cmd}")
        return False, None


def test_prediction(model, sample_data, model_type):
    """Teste la prédiction avec le modèle Python."""
    if sample_data is not None:
        sample_data_2d = np.array(sample_data).reshape(1, -1)
        
        if model_type == 'logistic':
            proba = model.predict_proba(sample_data_2d)[0][1]
            classe = model.predict(sample_data_2d)[0]
            return proba, classe
        elif model_type == 'tree':
            prediction = model.predict(sample_data_2d)[0]
            return prediction, None
        else:
            prediction = model.predict(sample_data_2d)[0]
            return prediction, None
    return None, None


def run_executable(executable_path):
    """Exécute le programme C compilé."""
    try:
        if '/' not in executable_path:
            executable_path = './' + executable_path
        result = subprocess.run(executable_path, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Erreurs:", result.stderr)
    except Exception as e:
        print(f"Erreur lors de l'exécution: {e}")


def main():
    """Fonction principale."""
    model_path = "regression.joblib"
    output_c_file = "model_prediction.c"
    
    if not os.path.exists(model_path):
        print(f"Erreur: Le fichier {model_path} n'existe pas!")
        sys.exit(1)
    
    model = load_model(model_path)
    model_type = detect_model_type(model)
    
    print(f"Type de modele detecte: {model_type}")
    
    if model_type == 'tree':
        tree_data = extract_tree_structure(model)
        print(f"Nombre de features: {tree_data['n_features']}")
        
        sample_data = None
        if hasattr(model, 'n_features_in_'):
            n_features = model.n_features_in_
            sample_data = np.ones(n_features)
            if n_features >= 1:
                sample_data[0] = 150.0
            if n_features >= 2:
                sample_data[1] = 2.0
            if n_features >= 3:
                sample_data[2] = 1.0
        
        python_pred, python_class = test_prediction(model, sample_data, model_type)
        c_code = generate_c_code(None, None, model_type, sample_data, tree_data)
    else:
        coef, intercept = extract_coefficients(model)
        print(f"Nombre de features: {len(coef)}")
        
        sample_data = None
        if hasattr(model, 'n_features_in_'):
            n_features = model.n_features_in_
            sample_data = np.ones(n_features)
            if n_features >= 1:
                sample_data[0] = 150.0
            if n_features >= 2:
                sample_data[1] = 2.0
            if n_features >= 3:
                sample_data[2] = 1.0
        
        python_pred, python_class = test_prediction(model, sample_data, model_type)
        c_code = generate_c_code(coef, intercept, model_type, sample_data, None)
    
    save_c_code(c_code, output_c_file)
    success, executable = compile_c_code(output_c_file)
    
    if success:
        if model_type == 'logistic':
            print(f"\nPrediction Python: {python_pred:.6f} | Classe: {python_class}")
        else:
            print(f"\nPrediction Python: {python_pred:.6f}")
        print(f"\nPrediction C:")
        run_executable(executable)
        print(f"\nFichiers generes: {output_c_file}, {executable}")
    else:
        print(f"Fichier genere: {output_c_file}")
        print(f"Commande de compilation: gcc -o model_prediction {output_c_file} -lm")


if __name__ == "__main__":
    main()

