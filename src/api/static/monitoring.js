"use strict";

const $ = id => document.getElementById(id);

let report;

function pretty(value) {
    return value.replaceAll("_", " ");
}

function number(value, digits = 2) {
    if (typeof value !== "number" ||
        !Number.isFinite(value)) {
        return "N/A";
    }

    return value.toFixed(digits);
}

function text(id, value) {
    $(id).textContent = value;
}

function addRow(table, values) {
    const row = document.createElement("tr");

    values.forEach(value => {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.appendChild(cell);
    });

    table.appendChild(row);

    return row;
}

function render() {
    const name = $("scenario").value;
    const scenario = report.scenarios[name];
    const metrics = scenario.performance;

    text("description", scenario.description);

    text(
        "reference-mae",
        number(report.reference_performance.mae) + " min"
    );

    text("current-mae", number(metrics.mae) + " min");

    text(
        "mae-change",
        scenario.mae_change_pct === null
            ? "N/A"
            : number(scenario.mae_change_pct, 1) + "%"
    );

    text("bias", number(metrics.bias) + " min");

    text(
        "prediction-psi",
        number(scenario.prediction_drift.psi, 3)
    );

    text(
        "target-psi",
        number(scenario.target_drift.psi, 3)
    );

    $("features").replaceChildren();

    Object.entries(scenario.feature_drift)
        .sort((a, b) => b[1].psi - a[1].psi)
        .forEach(([feature, result]) => {

            const row = addRow($("features"), [
                pretty(feature),
                number(result.reference_mean),
                number(result.current_mean),
                number(result.psi, 3),
                number(result.ks_statistic, 3),
                result.status
            ]);

            const cell = row.lastElementChild;

            if (["stable", "moderate", "significant"]
                .includes(result.status)) {
                cell.className = result.status;
            }
        });

    $("comparison").replaceChildren();

    Object.entries(report.scenarios)
        .forEach(([key, result]) => {

            const p = result.performance;

            addRow($("comparison"), [
                pretty(key),
                number(p.mae),
                number(p.rmse),
                number(p.bias),
                number(p.p90_error),
                result.significant_features.length
            ]);
        });

    const interpretations = {
        normal:
            "An independent synthetic sample under baseline conditions.",

        courier_shortage:
            "Changes in available couriers affect supply pressure and downstream delivery outcomes.",

        traffic_disruption:
            "Increased traffic changes input distributions and travel durations.",

        restaurant_disruption:
            "Actual preparation changes without changing the estimated preparation feature. Input drift alone may not identify accuracy degradation.",

        combined_disruption:
            "Multiple simultaneous disruptions test the model under hypothetical stressful marketplace conditions."
    };

    text(
        "interpretation",
        interpretations[name] || scenario.description
    );

    text(
        "metadata",
        `Model: ${report.model_name} | ` +
        `Version: ${report.model_version} | ` +
        `Orders per scenario: ${report.sample_size_per_scenario} | ` +
        `Source: ${report.data_source}`
    );
}

async function initialize() {
    try {
        const response = await fetch("/model/monitoring");

        if (!response.ok) {
            throw new Error(
                `Monitoring report HTTP ${response.status}`
            );
        }

        report = await response.json();

        Object.keys(report.scenarios)
            .forEach(name => {
                const option = document.createElement("option");
                option.value = name;
                option.textContent = pretty(name);
                $("scenario").appendChild(option);
            });

        $("scenario").addEventListener("change", render);

        render();

        text("status", "Monitoring report loaded.");

    } catch (error) {
        text("status", error.message);
    }
}

initialize();
