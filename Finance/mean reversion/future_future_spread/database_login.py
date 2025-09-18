#database_login.py
import psycopg2
from sqlalchemy import create_engine
import os 
# print(os.getcwd())
#c:\Users\Administrator\Desktop\Database Connection_setup\data_download
def connect_to_database(user_name, password):
    ''' 
    input
    username: 'amt'
    password: 'amt'
    '''
    try:
        # psycopg2 connection
        # Connect to your postgres DB
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="hemant",
            user=user_name,
            password=password
            )

        # Create a cursor object
        cur = conn.cursor()

        # Execute a query
        cur.execute("SELECT version();")

        # Fetch result
        record = cur.fetchone()
        print("You are connected to - ", record)

        # Close the connection
        # cur.close()
        # conn.close()

         # SQLAlchemy engine
        engine = create_engine("postgresql+psycopg2://amt:amt@localhost:5432/hemant")

        print("Database connection established.")
        return conn, engine
    
    except Exception as e:
        print("Failed to connect to the database.")
        print("Error:", e)
        return None, None