import sqlite3
connection=sqlite3.connect("trafic2.db")
cursor=connection.cursor()

table_info="""CREATE TABLE RULES(VIOLATION VARCHAR(25),PENALTY VARCHAR(35));"""
cursor.execute(table_info)
cursor.execute("""Insert Into RULES values('over speeding',' ₹1,000 - ₹2,000 (LMV), ₹2,000 - ₹4,000 (HMV)');""")
cursor.execute("""Insert Into RULES values('drunk driving',' ₹10,000 + 6 months jail (1st offense), ₹15,000 + 2 years jail (repeat offense)');""")
cursor.execute("""Insert Into RULES values('jumping red light','₹1,000 - ₹5,000 + license suspension');""")
cursor.execute("""Insert Into RULES values('driving without a license','₹5,000');""")
cursor.execute("""Insert Into RULES values('using mobile while driving','  ₹5,000 (1st offense), ₹10,000 (repeat offense)');""")
cursor.execute("""Insert Into RULES values('not wearing a seatbelt',' ₹1,000');""")
cursor.execute("""Insert Into RULES values('not wearing a helmet','₹1,000 + License suspension (up to 3 months)');""")
cursor.execute("""Insert Into RULES values('wrong lane driving','₹5,000 + license suspension');""")
cursor.execute("""Insert Into RULES values('hit and run',' ₹2,00,000 + 10 years jail (in case of death)');""")
cursor.execute("""Insert Into RULES values('rash & negligent driving','₹5,000 (1st offense), ₹10,000 + jail (repeat offense) ');""")
cursor.execute("""Insert Into RULES values('driving without insurance',' ₹2,000 (1st offense), ₹4,000 (repeat offense)');""")
cursor.execute("""Insert Into RULES values('parking violation','₹500 - ₹5,000 (varies by city)');""")
cursor.execute("""Insert Into RULES values('no pollution under control certificate','₹10,000');""")
cursor.execute("""Insert Into RULES values('violating one-way rule',' ₹500 - ₹1,500');""")
cursor.execute("""Insert Into RULES values('overloading','₹20,000 + ₹2,000 per extra ton (for goods vehicles) ');""")
cursor.execute("""Insert Into RULES values('riding more than 2 Persons','₹2,000 + license suspension');""")
cursor.execute("""Insert Into RULES values('minor driving a vehicle',' ₹25,000 + 3 years jail + vehicle deregistration + minor ineligible for DL until 25 years');""")

data=cursor.execute("""Select * from RULES""")

for row in data:
    print(row)

connection.commit()
connection.close()