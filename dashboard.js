const dataElement = document.getElementById('dashboard-data');
if (!dataElement) {
  throw new Error('Dashboard chart data is missing.');
}

const charts = JSON.parse(dataElement.textContent);
const teal = '#16b8a6';
const orange = '#f59e0b';
const chartText = '#a9bad0';
const chartFont = { family: '"DM Sans",system-ui,-apple-system,"Segoe UI",sans-serif', size: 11 };
const baseOptions = {
  responsive: true,
  maintainAspectRatio: false,
  interaction: { mode: 'nearest', intersect: false },
  plugins: {
    legend: { labels: { color: chartText, font: chartFont, usePointStyle: true, pointStyle: 'circle', boxWidth: 8, padding: 18 } },
    tooltip: {
      backgroundColor: '#071426',
      borderColor: '#294563',
      borderWidth: 1,
      titleColor: '#f4f7fb',
      bodyColor: '#dce7f5',
      padding: 11,
      displayColors: true,
      titleFont: chartFont,
      bodyFont: chartFont
    }
  },
  scales: {
    x: {
      ticks: { color: chartText, font: chartFont, maxRotation: 0, autoSkip: true },
      grid: { color: 'rgba(148,163,184,.10)', drawBorder: false },
      border: { color: 'rgba(148,163,184,.22)' }
    },
    y: {
      ticks: { color: chartText, font: chartFont },
      grid: { color: 'rgba(148,163,184,.10)', drawBorder: false },
      border: { display: false }
    }
  }
};

function getScoreStatusBins() {
  const normal = charts.score_bins_normal;
  const anomaly = charts.score_bins_anomaly;
  const totals = charts.score_bins;
  if (
    Array.isArray(normal) &&
    Array.isArray(anomaly) &&
    Array.isArray(totals) &&
    normal.length === totals.length &&
    anomaly.length === totals.length &&
    normal.every(Number.isInteger) &&
    anomaly.every(Number.isInteger) &&
    totals.every(Number.isInteger) &&
    normal.every((value, index) => value >= 0 && anomaly[index] >= 0 && value + anomaly[index] === totals[index]) &&
    normal.reduce((sum, value) => sum + value, 0) === charts.status[0] &&
    anomaly.reduce((sum, value) => sum + value, 0) === charts.status[1]
  ) {
    return { normal, anomaly };
  }
  return null;
}

function featurePoints(featureData, status) {
  if (
    !featureData ||
    !Array.isArray(featureData.feature_values) ||
    !Array.isArray(featureData.feature_rows) ||
    !Array.isArray(featureData.feature_status) ||
    featureData.feature_values.length !== featureData.feature_rows.length ||
    featureData.feature_values.length !== featureData.feature_status.length
  ) {
    return [];
  }
  return featureData.feature_values
    .map((value, index) => ({
      x: featureData.feature_rows[index],
      y: value,
      status: featureData.feature_status[index]
    }))
    .filter(point => Number.isFinite(point.x) && Number.isFinite(point.y) && point.status === status);
}

function featureHistogram(featureData) {
  if (
    !featureData ||
    !Array.isArray(featureData.feature_values) ||
    !Array.isArray(featureData.feature_status) ||
    featureData.feature_values.length !== featureData.feature_status.length
  ) {
    return { labels: [], normal: [], anomaly: [] };
  }

  const values = featureData.feature_values
    .map((value, index) => ({ value, status: featureData.feature_status[index] }))
    .filter(point => Number.isFinite(point.value) && ['NORMAL', 'ANOMALY'].includes(point.status));
  if (!values.length) return { labels: [], normal: [], anomaly: [] };

  const minimum = Math.min(...values.map(point => point.value));
  const maximum = Math.max(...values.map(point => point.value));
  const binCount = minimum === maximum ? 1 : 10;
  const binWidth = (maximum - minimum) / binCount;
  const normal = Array(binCount).fill(0);
  const anomaly = Array(binCount).fill(0);
  const labels = Array.from({ length: binCount }, (_, index) => {
    if (binCount === 1) return String(minimum);
    const start = minimum + index * binWidth;
    const end = index === binCount - 1 ? maximum : minimum + (index + 1) * binWidth;
    return `${Number(start.toPrecision(4))}–${Number(end.toPrecision(4))}`;
  });

  values.forEach(point => {
    const index = binCount === 1 ? 0 : Math.min(binCount - 1, Math.floor((point.value - minimum) / binWidth));
    (point.status === 'NORMAL' ? normal : anomaly)[index] += 1;
  });
  return { labels, normal, anomaly };
}

function rateTooltip(context) {
  const dataset = context.dataset;
  return ` ${context.raw}% (${dataset.anomalies[context.dataIndex]} anomalies / ${dataset.records[context.dataIndex]} rows)`;
}

function renderStatusChart() {
  const canvas = document.getElementById('statusChart');
  if (!canvas) return;

  new Chart(canvas, {
    type: 'doughnut',
    data: {
      labels: ['Normal', 'Anomaly'],
      datasets: [{
        data: charts.status,
        backgroundColor: [teal, orange],
        borderColor: '#0b1a2d',
        borderWidth: 5,
        hoverOffset: 7
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '73%',
      plugins: {
        legend: { position: 'bottom', labels: { color: chartText, padding: 20, font: chartFont, usePointStyle: true, pointStyle: 'circle', boxWidth: 8 } },
        tooltip: {
          ...baseOptions.plugins.tooltip,
          callbacks: {
            label: context => {
              const total = context.dataset.data.reduce((sum, value) => sum + value, 0);
              const percentage = total ? context.raw / total * 100 : 0;
              return ` ${context.label}: ${context.raw.toLocaleString()} (${percentage.toFixed(1)}%)`;
            }
          }
        }
      }
    },
    plugins: [{
      id: 'statusCenter',
      afterDraw(chart) {
        const arc = chart.getDatasetMeta(0).data[0];
        if (!arc) return;
        const total = charts.status.reduce((sum, value) => sum + value, 0);
        const context = chart.ctx;
        context.save();
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        context.fillStyle = '#a9bad0';
        context.font = `600 11px ${chartFont.family}`;
        context.fillText('TOTAL', arc.x, arc.y - 10);
        context.fillStyle = '#f4f7fb';
        context.font = `700 21px ${chartFont.family}`;
        context.fillText(total.toLocaleString(), arc.x, arc.y + 12);
        context.restore();
      }
    }]
  });
}

function renderScoreChart() {
  const canvas = document.getElementById('scoreChart');
  if (!canvas) return;

  const breakdown = getScoreStatusBins();
  const note = document.getElementById('scoreChartNote');
  if (!breakdown && note) {
    note.textContent = 'Overall score counts by range. Status totals are shown in the chart above.';
  }

  new Chart(canvas, {
    type: 'bar',
    data: {
      labels: charts.score_bins.map((_, index) => `${(index / 10).toFixed(1)}–${((index + 1) / 10).toFixed(1)}`),
      datasets: breakdown
        ? [
            { label: 'Normal', data: breakdown.normal, backgroundColor: teal, borderRadius: 5, stack: 'status' },
            { label: 'Anomaly', data: breakdown.anomaly, backgroundColor: orange, borderRadius: 5, stack: 'status' }
          ]
        : [{ label: 'All records', data: charts.score_bins, backgroundColor: '#94a3b8', borderRadius: 4 }]
    },
    options: {
      ...baseOptions,
      scales: {
        ...baseOptions.scales,
        x: { ...baseOptions.scales.x, stacked: Boolean(breakdown), title: { display: true, text: 'Anomaly score', color: chartText, font: chartFont } },
        y: { ...baseOptions.scales.y, beginAtZero: true, stacked: Boolean(breakdown), title: { display: true, text: 'Record count', color: chartText, font: chartFont } }
      },
      plugins: {
        ...baseOptions.plugins,
        tooltip: {
          ...baseOptions.plugins.tooltip,
          callbacks: {
            label: context => {
              const count = context.raw;
              const total = charts.status.reduce((sum, value) => sum + value, 0);
              const percentage = total ? count / total * 100 : 0;
              return ` ${context.dataset.label}: ${count.toLocaleString()} (${percentage.toFixed(1)}% of all records)`;
            }
          }
        }
      }
    },
    plugins: [{
      id: 'scoreThreshold',
      afterDatasetsDraw(chart) {
        const threshold = Number(charts.threshold);
        const scale = chart.scales.x;
        if (!Number.isFinite(threshold) || !scale || threshold < 0 || threshold > 1) return;

        const position = Math.min(charts.score_bins.length - 0.5, Math.max(-0.5, threshold * 10 - 0.5));
        const x = scale.getPixelForValue(position);
        const { top, bottom } = chart.chartArea;
        const context = chart.ctx;
        context.save();
        context.strokeStyle = '#f8fafc';
        context.setLineDash([4, 4]);
        context.lineWidth = 1.5;
        context.beginPath();
        context.moveTo(x, top);
        context.lineTo(x, bottom);
        context.stroke();
        context.setLineDash([]);
        context.fillStyle = '#f8fafc';
        context.font = `600 10px ${chartFont.family}`;
        context.textAlign = x > chart.chartArea.right - 58 ? 'right' : 'left';
        context.fillText(`Cutoff ${threshold.toFixed(2)}`, x + (context.textAlign === 'left' ? 5 : -5), top + 12);
        context.restore();
      }
    }]
  });
}

function renderGenericCharts() {
  const featureCanvas = document.getElementById('genericFeatureChart');
  if (!featureCanvas) return;

  const featureChart = new Chart(featureCanvas, {
    type: 'scatter',
    data: {
      datasets: [
        { label: 'Normal', data: featurePoints(charts, 'NORMAL'), backgroundColor: teal, borderColor: '#0b1a2d', borderWidth: 1, pointRadius: 3.5, pointHoverRadius: 6 },
        { label: 'Anomaly', data: featurePoints(charts, 'ANOMALY'), backgroundColor: orange, borderColor: '#0b1a2d', borderWidth: 1, pointRadius: 4.5, pointHoverRadius: 7 }
      ]
    },
    options: {
      ...baseOptions,
      scales: {
        ...baseOptions.scales,
        x: { ...baseOptions.scales.x, title: { display: true, text: 'Row number', color: chartText, font: chartFont } },
        y: { ...baseOptions.scales.y, title: { display: true, text: charts.feature_name, color: chartText, font: chartFont } }
      }
    }
  });

  const distributionCanvas = document.getElementById('featureDistributionChart');
  const distribution = distributionCanvas
    ? new Chart(distributionCanvas, {
        type: 'bar',
        data: {
          labels: [],
          datasets: [
            { label: 'Normal', data: [], backgroundColor: teal, borderRadius: 4, stack: 'status' },
            { label: 'Anomaly', data: [], backgroundColor: orange, borderRadius: 4, stack: 'status' }
          ]
        },
        options: {
          ...baseOptions,
          scales: {
            ...baseOptions.scales,
            x: { ...baseOptions.scales.x, stacked: true, title: { display: true, text: 'Feature value range', color: chartText, font: chartFont } },
            y: { ...baseOptions.scales.y, beginAtZero: true, stacked: true, title: { display: true, text: 'Record count', color: chartText, font: chartFont } }
          }
        }
      })
    : null;
  if (distribution) updateFeatureDistribution(distribution, charts);

  const featureSelect = document.getElementById('featureSelect');
  if (featureSelect) {
    featureSelect.addEventListener('change', async event => {
      const error = document.getElementById('featureChartError');
      if (error) error.classList.add('d-none');
      try {
        const response = await fetch(`/dashboard/feature-data?feature=${encodeURIComponent(event.target.value)}`);
        const featureData = await response.json();
        if (!response.ok) throw new Error(featureData.error || 'Could not load this feature.');
        featureChart.data.datasets[0].data = featurePoints(featureData, 'NORMAL');
        featureChart.data.datasets[1].data = featurePoints(featureData, 'ANOMALY');
        featureChart.options.scales.y.title.text = featureData.feature_name;
        featureChart.update();
        if (distribution) updateFeatureDistribution(distribution, featureData);
        document.getElementById('featureChartTitle').textContent =
          `${featureData.feature_name} values by row · normal records in teal, anomalies in orange.`;
      } catch (errorDetails) {
        if (!error) throw errorDetails;
        error.textContent = errorDetails.message;
        error.classList.remove('d-none');
      }
    });
  }

  const categoryCanvas = document.getElementById('categoryChart');
  if (categoryCanvas) {
    new Chart(categoryCanvas, {
      type: 'bar',
      data: {
        labels: charts.category_labels,
        datasets: [{
          label: 'Anomaly rate (%)',
          data: charts.category_values,
          backgroundColor: orange,
          borderRadius: 4,
          records: charts.category_records,
          anomalies: charts.category_anomalies
        }]
      },
      options: {
        ...baseOptions,
        indexAxis: 'y',
        scales: {
          ...baseOptions.scales,
          x: { ...baseOptions.scales.x, beginAtZero: true, title: { display: true, text: 'Anomaly rate (%)', color: chartText, font: chartFont } }
        },
        plugins: {
          ...baseOptions.plugins,
          tooltip: { ...baseOptions.plugins.tooltip, callbacks: { label: rateTooltip } }
        }
      }
    });
  }

  const trendCanvas = document.getElementById('genericTrendChart');
  if (trendCanvas) {
    renderTrendChart(trendCanvas, orange, 'rgba(245,158,11,.12)', 3, 0.25);
  }
}

function updateFeatureDistribution(chart, featureData) {
  const histogram = featureHistogram(featureData);
  chart.data.labels = histogram.labels;
  chart.data.datasets[0].data = histogram.normal;
  chart.data.datasets[1].data = histogram.anomaly;
  chart.update();
}

function renderTrendChart(canvas, color, backgroundColor, pointRadius, tension) {
  new Chart(canvas, {
    type: 'line',
    data: {
      labels: charts.trend_labels,
      datasets: [{
        label: 'Anomaly rate (%)',
        data: charts.trend_values,
        borderColor: color,
        backgroundColor,
        pointRadius,
        fill: true,
        tension,
        anomalies: charts.trend_anomalies,
        records: charts.trend_records
      }]
    },
    options: {
      ...baseOptions,
      scales: {
        ...baseOptions.scales,
        y: { ...baseOptions.scales.y, beginAtZero: true, title: { display: true, text: 'Anomaly rate (%)', color: chartText } }
      },
      plugins: {
        ...baseOptions.plugins,
        tooltip: { ...baseOptions.plugins.tooltip, callbacks: { label: rateTooltip } }
      }
    }
  });
}

function renderInventoryCharts() {
  const scatterCanvas = document.getElementById('scatterChart');
  if (!scatterCanvas) return;

  const salesStock = charts.sales_stock || { sales: [], stock: [], status: [] };
  const salesPoints = Array.isArray(salesStock.sales)
    ? salesStock.sales
      .map((sales, index) => ({ x: sales, y: salesStock.stock[index], status: salesStock.status[index] }))
      .filter(point => Number.isFinite(point.x) && Number.isFinite(point.y))
    : [];

  new Chart(scatterCanvas, {
    type: 'scatter',
    data: {
      datasets: [
        { label: 'Normal', data: salesPoints.filter(point => point.status === 'NORMAL'), backgroundColor: teal, pointRadius: 3 },
        { label: 'Anomaly', data: salesPoints.filter(point => point.status === 'ANOMALY'), backgroundColor: orange, pointRadius: 4 }
      ]
    },
    options: {
      ...baseOptions,
      scales: {
        ...baseOptions.scales,
        x: { ...baseOptions.scales.x, title: { display: true, text: 'Units sold', color: chartText, font: chartFont } },
        y: { ...baseOptions.scales.y, title: { display: true, text: 'Inventory level', color: chartText, font: chartFont } }
      }
    }
  });

  const productCanvas = document.getElementById('productChart');
  if (productCanvas) {
    new Chart(productCanvas, {
      type: 'bar',
      data: {
        labels: charts.product_labels,
        datasets: [{ label: 'Anomalies', data: charts.product_values, backgroundColor: teal, borderRadius: 4 }]
      },
      options: { ...baseOptions, indexAxis: 'y', plugins: { ...baseOptions.plugins, legend: { display: false } } }
    });
  }

  const trendCanvas = document.getElementById('trendChart');
  if (trendCanvas) {
    renderTrendChart(trendCanvas, teal, 'rgba(22,184,166,.15)', 2, 0.3);
  }
}

renderStatusChart();
renderScoreChart();
renderGenericCharts();
renderInventoryCharts();
