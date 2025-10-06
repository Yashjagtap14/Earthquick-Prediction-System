async function predict() {
  const magnitude = parseFloat(document.getElementById("magnitude").value);
  const depth = parseFloat(document.getElementById("depth").value);
  const cdi = parseFloat(document.getElementById("cdi").value);
  const mmi = parseFloat(document.getElementById("mmi").value);
  const sig = parseFloat(document.getElementById("sig").value);

  const response = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ magnitude, depth, cdi, mmi, sig }),
  });

  const result = await response.json();
  document.getElementById("alertResult").innerText = "Alert: " + result.alert;
  document.getElementById("statusResult").innerText = "Status: " + result.status;
}
