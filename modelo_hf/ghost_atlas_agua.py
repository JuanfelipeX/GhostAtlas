"""GHOST ATLAS · Detector de agua para Sentinel-2 (red neuronal 12 → 16 → 8 → 1).

Archivo independiente: solo necesita numpy y scipy. No usa pickle; los pesos están en pesos.npz
y la configuración en config.json.

    from ghost_atlas_agua import ModeloAgua
    modelo = ModeloAgua.cargar("modelo_hf")
    prob, agua = modelo.predecir(bandas)
    # bandas: dict con "blue", "green", "red", "nir", "swir16" -> matrices 2D de reflectancia (0–1)
    # prob:   probabilidad de agua por píxel (NaN donde no hay dato)
    # agua:   máscara booleana (prob ≥ umbral)
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter


class ModeloAgua:
    def __init__(self, pesos, config):
        self.config = config
        n = len(config["arquitectura"]) - 1
        self.W = [pesos[f"W{i}"] for i in range(n)]
        self.b = [pesos[f"b{i}"] for i in range(n)]
        self.media, self.desv = pesos["media"], pesos["desv"]
        self.umbral = config["umbral"]
        self.ventana = config["ventana_contexto"]
        self.caracteristicas = config["caracteristicas"]
        self.bandas = config["bandas"]

    @classmethod
    def cargar(cls, carpeta):
        carpeta = Path(carpeta)
        config = json.loads((carpeta / "config.json").read_text(encoding="utf-8"))
        with np.load(carpeta / "pesos.npz") as z:
            pesos = {k: z[k] for k in z.files}
        return cls(pesos, config)

    # ------------------------------------------------------------ 1. variables de entrada
    @staticmethod
    def _indice(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (a - b) / (a + b)

    def _media_desv(self, x, valido):
        m = valido & np.isfinite(x)
        x0 = np.where(m, x, 0).astype(np.float64)
        den = uniform_filter(m.astype(np.float64), self.ventana)
        with np.errstate(divide="ignore", invalid="ignore"):
            media = uniform_filter(x0, self.ventana) / den
            var = uniform_filter(x0 ** 2, self.ventana) / den - media ** 2
        return media.astype(np.float32), np.sqrt(np.clip(var, 0, None)).astype(np.float32)

    def mascara_valida(self, bandas):
        return np.all([np.isfinite(bandas[b]) & (bandas[b] > 0) for b in self.bandas], axis=0)

    def calcular_variables(self, bandas, valido):
        """Tabla (n_píxeles_válidos × 12) en el orden de config["caracteristicas"]."""
        d = {b: bandas[b] for b in self.bandas}
        d["ndwi"] = self._indice(d["green"], d["nir"])
        d["mndwi"] = self._indice(d["green"], d["swir16"])
        d["ndvi"] = self._indice(d["nir"], d["red"])
        for i in ("ndwi", "mndwi"):
            d[f"{i}_media{self.ventana}"], d[f"{i}_desv{self.ventana}"] = self._media_desv(d[i], valido)
        F = np.stack([d[n][valido] for n in self.caracteristicas], axis=1).astype(np.float32)
        return np.nan_to_num(F, nan=0.0)

    # ------------------------------------------------------------ 2. red neuronal
    def _adelante(self, F):
        a, zs = (F - self.media) / self.desv, []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            zs.append(z)
            a = np.maximum(z, 0) if i < len(self.W) - 1 else 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return a[:, 0], zs

    def probabilidad(self, F):
        return self._adelante(F)[0]

    def gradiente(self, F):
        """∂p/∂x por variable (por 1 desviación estándar): positivo = empuja hacia 'agua'."""
        p, zs = self._adelante(F)
        d = (p * (1 - p))[:, None]
        for i in reversed(range(len(self.W))):
            d = d @ self.W[i].T
            if i > 0:
                d = d * (zs[i - 1] > 0)
        return d

    # ------------------------------------------------------------ 3. imagen completa
    def predecir(self, bandas, valido=None):
        valido = self.mascara_valida(bandas) if valido is None else valido
        prob = np.full(valido.shape, np.nan, np.float32)
        if valido.any():
            prob[valido] = self.probabilidad(self.calcular_variables(bandas, valido))
        return prob, np.nan_to_num(prob, nan=0.0) >= self.umbral
