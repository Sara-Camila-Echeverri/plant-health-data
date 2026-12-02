"""Interfaz web local para el diagnóstico vegetal."""

import argparse
import json
import math
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from diagnostico import cargar_config, diagnosticar, umbrales_categoria


WEB = Path(__file__).with_name("web")
ARCHIVOS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/estilos.css": ("estilos.css", "text/css; charset=utf-8"),
    "/interfaz.js": ("interfaz.js", "text/javascript; charset=utf-8"),
}
FIGURAS = WEB.parent.parent / "reports" / "figures"
GRAFICAS_PUBLICADAS = {
    "/figuras/01_histogramas_distribucion.png": "01_histogramas_distribucion.png",
    "/figuras/02_boxplots_ambientales.png": "02_boxplots_ambientales.png",
    "/figuras/02_boxplots_fisiologicas.png": "02_boxplots_fisiologicas.png",
    "/figuras/03_correlacion_heatmap.png": "03_correlacion_heatmap.png",
    "/figuras/04_target_countplot.png": "04_target_countplot.png",
    "/figuras/05_pairplot_fisiologicas.png": "05_pairplot_fisiologicas.png",
    "/figuras/06_pairplot_ambientales.png": "06_pairplot_ambientales.png",
    "/figuras/07_indice_salud_distribucion.png": "07_indice_salud_distribucion.png",
    "/figuras/08_predicho_vs_real.png": "08_predicho_vs_real.png",
    "/figuras/09_analisis_residuos_lineal.png": "09_analisis_residuos_lineal.png",
    "/figuras/10_coeficientes_lineal_vs_ridge.png": "10_coeficientes_lineal_vs_ridge.png",
    "/figuras/11_cv_r2_boxplots.png": "11_cv_r2_boxplots.png",
    "/figuras/12_importancia_variables.png": "12_importancia_variables.png",
    "/figuras/13_confusion_matrices.png": "13_confusion_matrices.png",
    "/figuras/14_cv_accuracy_boxplot.png": "14_cv_accuracy_boxplot.png",
    "/figuras/15_rf_top10_importancia.png": "15_rf_top10_importancia.png",
    "/figuras/16_indice_v2_distribucion.png": "16_indice_v2_distribucion.png",
    "/figuras/17_predicho_vs_real_all_models.png": "17_predicho_vs_real_all_models.png",
    "/figuras/18_residuos_mejor_modelo.png": "18_residuos_mejor_modelo.png",
    "/figuras/19_coeficientes_lineal_ridge.png": "19_coeficientes_lineal_ridge.png",
    "/figuras/20_rf_importancia_regressor.png": "20_rf_importancia_regressor.png",
    "/figuras/21_comparacion_11vs2_vars.png": "21_comparacion_11vs2_vars.png",
}
MAX_BYTES = 8192


def datos_formulario(config):
    variables = config["variables"]
    ejemplo = {
        nombre: round((rango["ideal_min"] + rango["ideal_max"]) / 2, 2)
        for nombre, rango in variables.items()
    }
    nitrogeno = variables.get("Nitrogen_Level")
    if nitrogeno:
        ejemplo["Nitrogen_Level"] = round(
            nitrogeno["abs_min"] + 0.8 * (nitrogeno["ideal_min"] - nitrogeno["abs_min"]), 2
        )
    atencion, excelente = umbrales_categoria(config)
    return {
        "variables": {
            nombre: {"unidad": rango.get("unidad", "")}
            for nombre, rango in variables.items()
        },
        "ejemplo": ejemplo,
        "umbrales": {"atencion": atencion, "excelente": excelente},
    }


def leer_mediciones(datos, variables):
    if not isinstance(datos, dict):
        raise ValueError("Envía un conjunto de mediciones.")
    valores = {}
    for nombre in variables:
        valor = datos.get(nombre)
        if type(valor) not in (int, float) or not math.isfinite(valor):
            raise ValueError("Completa todas las mediciones con números válidos.")
        valores[nombre] = valor
    return valores


class Interfaz(BaseHTTPRequestHandler):
    def responder(self, estado, contenido, tipo):
        self.send_response(estado)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(contenido)

    def json(self, estado, datos):
        contenido = json.dumps(datos, ensure_ascii=False).encode("utf-8")
        self.responder(estado, contenido, "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/api/configuracion":
            self.json(HTTPStatus.OK, datos_formulario(cargar_config()))
            return
        figura = GRAFICAS_PUBLICADAS.get(self.path)
        if figura is not None:
            try:
                contenido = (FIGURAS / figura).read_bytes()
            except FileNotFoundError:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self.responder(HTTPStatus.OK, contenido, "image/png")
            return
        archivo = ARCHIVOS.get(self.path)
        if archivo is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        nombre, tipo = archivo
        self.responder(HTTPStatus.OK, (WEB / nombre).read_bytes(), tipo)

    def do_POST(self):
        if self.path != "/api/diagnostico":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Formato de mediciones inválido.")
            cantidad = int(self.headers.get("Content-Length", "0"))
            if not 0 < cantidad <= MAX_BYTES:
                raise ValueError("Tamaño de la solicitud inválido.")
            try:
                datos = json.loads(self.rfile.read(cantidad))
            except (ValueError, UnicodeError) as error:
                raise ValueError("Las mediciones recibidas no se pudieron leer.") from error
            config = cargar_config()
            valores = leer_mediciones(datos, config["variables"])
        except (ValueError, OverflowError) as error:
            self.json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        resultado = asdict(diagnosticar(valores, config=config))
        resultado["umbrales"] = dict(zip(("atencion", "excelente"), umbrales_categoria(config)))
        self.json(HTTPStatus.OK, resultado)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puerto", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.puerto), Interfaz) as servidor:
        print(f"Interfaz disponible en http://127.0.0.1:{servidor.server_port}", flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
