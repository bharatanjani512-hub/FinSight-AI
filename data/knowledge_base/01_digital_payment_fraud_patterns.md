# Common Digital Payment (UPI) Fraud Patterns

Digital payment systems such as UPI make transfers instant and convenient. The same speed makes them attractive to fraudsters, because money can move before a victim notices. The patterns below are widely described by banks, payment providers and consumer-awareness campaigns.

## Social engineering and phishing
Fraudsters pretend to be bank staff, customer support, delivery agents or government officials. They persuade the victim to share a UPI PIN or OTP, or to approve a payment request. A key fact for users: a UPI PIN is only ever needed to SEND money, never to RECEIVE money.

## Fake collect (payment) requests
The fraudster sends a "collect request" disguised as a refund, prize or cashback. If the victim enters their PIN, money leaves their account instead of arriving.

## Malicious QR codes
Scanning a QR code is meant for paying. Fraudsters send QR codes claiming the victim will "receive" money, but scanning and approving actually sends money to the fraudster.

## Remote-access / screen-sharing apps
Victims are asked to install screen-sharing apps "for support". The fraudster can then watch PIN entry or control the device.

## SIM swap and account takeover
A fraudster obtains a duplicate SIM or the victim's credentials and then operates the account from a new device. Signals often include a new device, a changed location and failed PIN attempts.

## Mule accounts and rapid movement of funds
Stolen money is quickly moved through several accounts ("money mules") to make recovery harder. This can appear as many transactions in a short time (high velocity).

## Behavioural warning signs used in fraud detection
Fraud detection models usually look at signals such as:
- a transaction from a new or unrecognised device
- an IP / geolocation that does not match the user's usual city
- several failed PIN attempts shortly before the payment
- many rapid successive transactions (velocity)
- an amount far from the user's normal spending pattern
- unusual timing, such as late-night transactions
- incomplete KYC (identity verification) on the account

No single signal proves fraud. Legitimate users also change phones, travel and make large purchases. That is why systems combine many signals and why flagged transactions should be reviewed rather than automatically treated as fraud.
