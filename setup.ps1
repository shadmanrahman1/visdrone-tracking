# One-time environment setup — run in PowerShell
# Creates venv on F: drive (never touches C:)

$venv = "F:\DevEnv\venvs\antls"

if (-not (Test-Path $venv)) {
    Write-Host "Creating venv..." -ForegroundColor Cyan
    python -m venv $venv
}

& "$venv\Scripts\Activate.ps1"

pip install --upgrade pip -q

Write-Host "Installing PyTorch (CUDA 12.1 for RTX 3050)..." -ForegroundColor Cyan
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q

pip install -r requirements.txt -q

python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

Write-Host "`nDone! To activate later:" -ForegroundColor Green
Write-Host "  . F:\DevEnv\venvs\antls\Scripts\Activate.ps1"
