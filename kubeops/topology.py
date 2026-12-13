SERVICES = ["Frontend", "APIGateway", "Auth", "Payment", "Database"]
CALLS = [("Frontend", "APIGateway"), ("APIGateway", "Auth"), ("APIGateway", "Payment"),
         ("Auth", "Database"), ("Payment", "Database")]
