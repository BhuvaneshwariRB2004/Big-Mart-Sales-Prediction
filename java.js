document.getElementById("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      product_id: document.getElementById("product_id").value,
      item_mrp: document.getElementById("item_mrp").value,
      stock: document.getElementById("stock").value,
    }),
  });

  const data = await response.json();
  document.getElementById("result").innerHTML = `
    <strong>Predicted Sales:</strong> ${data.predicted_sales} <br>
    <strong>Current Stock:</strong> ${data.stock} <br>
    <strong>Action:</strong> ${data.restock_needed ? 'Restock' : 'Stock OK'}
  `;
});
