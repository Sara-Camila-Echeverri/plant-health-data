"use strict";

const grupos = {
    Suelo: {
        Soil_Moisture: "Humedad del suelo",
        Soil_Temperature: "Temperatura del suelo",
        Soil_pH: "pH del suelo",
        Nitrogen_Level: "Nitrógeno",
        Phosphorus_Level: "Fósforo",
        Potassium_Level: "Potasio",
    },
    Ambiente: {
        Ambient_Temperature: "Temperatura del aire",
        Humidity: "Humedad del aire",
        Light_Intensity: "Intensidad de luz",
    },
    Planta: {
        Chlorophyll_Content: "Contenido de clorofila",
        Electrochemical_Signal: "Señal electroquímica",
    },
};
const nombres = Object.assign({}, ...Object.values(grupos));
const unidadesCortas = {
    "grados Celsius": "°C",
    "mg N / kg suelo": "mg N/kg",
    "mg P / kg suelo": "mg P/kg",
    "mg K / kg suelo": "mg K/kg",
    "lux (relativo al sensor)": "lux",
    "unidades relativas (SPAD aprox.)": "SPAD",
    "mV (relativo al sensor)": "mV",
};
const categorias = {
    Excelente: ["Excelente", "excelente"],
    "Atencion Requerida": ["Atención", "atencion"],
    Critico: ["Crítico", "critico"],
};

const form = document.getElementById("mediciones");
const campos = document.getElementById("campos");
const botonEjemplo = document.getElementById("ejemplo");
const botonCalcular = document.getElementById("calcular");
const botonLimpiar = document.getElementById("limpiar");
const valor = document.getElementById("valor");
const avance = document.getElementById("avance");
const categoria = document.getElementById("categoria");
const detalle = document.getElementById("detalle");
const limite = document.getElementById("limitante");
const alertas = document.getElementById("alertas");
const orientacion = document.getElementById("orientacion");
const error = document.getElementById("error");
const tituloResultado = document.getElementById("titulo-resultado");
const formato = new Intl.NumberFormat("es-CO", {maximumFractionDigits: 4});
const camposPorVariable = new Map();
let configuracion;
let solicitudActual;

function unidadCorta(nombre) {
    const unidad = configuracion.variables[nombre].unidad;
    return unidadesCortas[unidad] ?? unidad;
}

function mostrarError(mensaje = "") {
    error.textContent = mensaje;
    error.hidden = !mensaje;
}

function agregarGrupo(nombreGrupo, variables) {
    const fieldset = document.createElement("fieldset");
    const leyenda = document.createElement("legend");
    leyenda.textContent = nombreGrupo;
    const cuadricula = document.createElement("div");
    cuadricula.className = "cuadricula";

    for (const [nombre, titulo] of variables) {
        const campo = document.createElement("div");
        campo.className = "campo";
        const etiqueta = document.createElement("label");
        etiqueta.htmlFor = nombre;
        etiqueta.textContent = titulo;

        const entrada = document.createElement("div");
        entrada.className = "entrada";
        const numero = document.createElement("input");
        numero.type = "number";
        numero.inputMode = "decimal";
        numero.step = "any";
        numero.id = nombre;
        numero.name = nombre;
        numero.required = true;
        entrada.append(numero);

        const unidad = unidadCorta(nombre);
        if (unidad && unidad !== "pH") {
            const texto = document.createElement("span");
            texto.className = "unidad";
            texto.id = nombre + "-unidad";
            texto.textContent = unidad;
            texto.title = configuracion.variables[nombre].unidad;
            numero.setAttribute("aria-describedby", texto.id);
            entrada.append(texto);
        }
        campo.append(etiqueta, entrada);
        cuadricula.append(campo);
        camposPorVariable.set(nombre, numero);
    }
    fieldset.append(leyenda, cuadricula);
    campos.append(fieldset);
}

function posicionarUmbrales(umbrales) {
    document.getElementById("marca-atencion").style.left = umbrales.atencion + "%";
    document.getElementById("marca-excelente").style.left = umbrales.excelente + "%";
}

function reiniciarResultado() {
    solicitudActual?.abort();
    solicitudActual = undefined;
    botonCalcular.disabled = !configuracion;
    mostrarError();
    valor.textContent = "—";
    categoria.className = "estado-inicial";
    categoria.textContent = "Aún sin diagnóstico";
    avance.style.width = "0%";
    detalle.hidden = true;
    orientacion.hidden = false;
}

function mostrarResultado(datos) {
    valor.textContent = formato.format(datos.indice_salud);
    avance.style.width = datos.indice_salud + "%";
    posicionarUmbrales(datos.umbrales);
    const [texto, clase] = categorias[datos.categoria];
    categoria.textContent = texto;
    categoria.className = "estado " + clase;

    const limitantes = datos.variables_limitantes;
    const descripcion = limitantes.map(nombre =>
        (nombres[nombre] ?? nombre) + " (" + formato.format(datos.detalle_scores[nombre]) + "/1)"
    ).join(" y ");
    limite.textContent = limitantes.length === 2 ? "Empate: " + descripcion : descripcion;
    if (!limitantes.length) {
        limite.textContent = "Sin variable limitante en la configuración activa.";
    }

    alertas.replaceChildren();
    if (datos.alertas.length === 0) {
        const mensaje = document.createElement("p");
        mensaje.textContent = "Todas las mediciones están dentro de su rango ideal.";
        alertas.append(mensaje);
    } else {
        const lista = document.createElement("ul");
        lista.className = "lista-alertas";
        for (const alerta of datos.alertas) {
            const item = document.createElement("li");
            const titulo = document.createElement("strong");
            titulo.textContent = nombres[alerta.nombre] ?? alerta.nombre;
            const resumen = document.createElement("span");
            const unidad = unidadCorta(alerta.nombre);
            resumen.textContent = [
                "Medición " + formato.format(alerta.valor) + (unidad ? " " + unidad : ""),
                "Ideal " + formato.format(alerta.ideal_min) + "–" + formato.format(alerta.ideal_max),
                "Puntaje " + formato.format(alerta.score) + "/1",
            ].join(" · ");
            item.append(titulo, resumen);
            lista.append(item);
        }
        alertas.append(lista);
    }
    orientacion.hidden = true;
    detalle.hidden = false;
    if (window.matchMedia("(max-width: 49rem)").matches) {
        tituloResultado.tabIndex = -1;
        tituloResultado.focus({preventScroll: true});
        tituloResultado.closest(".resultado").scrollIntoView({block: "start"});
    }
}

async function calcular(evento) {
    evento.preventDefault();
    if (!configuracion || solicitudActual) return;
    mostrarError();
    const mediciones = Object.fromEntries(
        Array.from(camposPorVariable, ([nombre, numero]) => [nombre, numero.valueAsNumber])
    );
    const solicitud = new AbortController();
    solicitudActual = solicitud;
    botonCalcular.disabled = true;
    try {
        const respuesta = await fetch("/api/diagnostico", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(mediciones),
            signal: solicitud.signal,
        });
        const datos = await respuesta.json();
        if (solicitud !== solicitudActual) return;
        if (respuesta.ok) {
            mostrarResultado(datos);
        } else {
            mostrarError(datos.error ?? "No se pudo calcular el índice.");
        }
    } catch (fallo) {
        if (fallo.name !== "AbortError") {
            mostrarError("No se pudo calcular el índice. Verifica que la interfaz siga abierta en Python.");
        }
    } finally {
        if (solicitud === solicitudActual) {
            solicitudActual = undefined;
            botonCalcular.disabled = false;
        }
    }
}

async function iniciar() {
    try {
        const respuesta = await fetch("/api/configuracion");
        if (!respuesta.ok) throw new Error("Configuración no disponible");
        configuracion = await respuesta.json();
        campos.replaceChildren();

        for (const [grupo, variables] of Object.entries(grupos)) {
            const presentes = Object.entries(variables).filter(([nombre]) => nombre in configuracion.variables);
            if (presentes.length) agregarGrupo(grupo, presentes);
        }
        const otras = Object.keys(configuracion.variables)
            .filter(nombre => !camposPorVariable.has(nombre))
            .map(nombre => [nombre, nombre]);
        if (otras.length) agregarGrupo("Otras mediciones", otras);

        posicionarUmbrales(configuracion.umbrales);
        for (const boton of [botonEjemplo, botonCalcular, botonLimpiar]) boton.disabled = false;
    } catch {
        campos.replaceChildren();
        mostrarError("No se pudieron cargar las variables. Recarga la página para intentarlo de nuevo.");
    } finally {
        campos.setAttribute("aria-busy", "false");
    }
}

form.addEventListener("submit", calcular);
form.addEventListener("input", reiniciarResultado);
form.addEventListener("reset", reiniciarResultado);
botonEjemplo.addEventListener("click", () => {
    reiniciarResultado();
    for (const [nombre, numero] of camposPorVariable) {
        numero.value = configuracion.ejemplo[nombre];
    }
    form.requestSubmit();
});
const pestanas = Array.from(document.querySelectorAll(".pestanas [role='tab']"));

function activarPestana(activa) {
    for (const pestana of pestanas) {
        const seleccionada = pestana === activa;
        pestana.setAttribute("aria-selected", String(seleccionada));
        pestana.tabIndex = seleccionada ? 0 : -1;
        document.getElementById(pestana.getAttribute("aria-controls")).hidden = !seleccionada;
    }
}

for (const [posicion, pestana] of pestanas.entries()) {
    pestana.addEventListener("click", () => activarPestana(pestana));
    pestana.addEventListener("keydown", evento => {
        const destinos = {
            ArrowLeft: (posicion - 1 + pestanas.length) % pestanas.length,
            ArrowRight: (posicion + 1) % pestanas.length,
            Home: 0,
            End: pestanas.length - 1,
        };
        if (!Object.hasOwn(destinos, evento.key)) return;
        evento.preventDefault();
        const siguiente = pestanas[destinos[evento.key]];
        activarPestana(siguiente);
        siguiente.focus();
    });
}
iniciar();
