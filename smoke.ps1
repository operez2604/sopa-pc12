param([string]$Url="http://localhost:8000", [string]$Image="examples/desfase.jpg")
$cred=Get-Credential -Message "Cuenta SOPA"
$auth=$cred.UserName+":"+$cred.GetNetworkCredential().Password
curl.exe -i "$Url/health"
curl.exe -i "$Url/info"
curl.exe -i -u $auth "$Url/info"
curl.exe -i -u $auth -F "file=@$Image" "$Url/predict"
