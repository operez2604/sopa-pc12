param([string]$Url="http://localhost:8000", [string]$Image="examples/desfase.jpg")
$cred=Get-Credential -Message "Cuenta SOPA"
$auth=$cred.UserName+":"+$cred.GetNetworkCredential().Password
curl.exe --connect-timeout 2 --max-time 15 -i "$Url/health"
curl.exe --connect-timeout 2 --max-time 15 -i "$Url/info"
curl.exe --connect-timeout 2 --max-time 15 -i -u $auth "$Url/info"
curl.exe --connect-timeout 2 --max-time 15 -i -u $auth -F "file=@$Image" "$Url/predict?mode=b"
curl.exe --connect-timeout 2 --max-time 15 -i -u $auth -F "file=@$Image" "$Url/predict?mode=c"
