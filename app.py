import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------ 1️⃣ Load and Clean Data ------------------
def load_and_clean_data(file_path):
    df = pd.read_csv(
        file_path,
        encoding="latin1",
        dtype={
            "Maths":"float64",
            "Science":"float64",
            "English":"float64",
            "Attendance":"float64",
            "Age":"float64"
        },
        na_values=["nan", "NaN"]
    )
    df["Attendance"].fillna(df["Attendance"].median(), inplace=True)
    df["Age"].fillna(df["Age"].mode()[0], inplace=True)
    df[["Maths","Science","English"]] = df[["Maths","Science","English"]].interpolate()
    return df
# ------------------ 2️⃣ Prepare Columns ------------------
def prepare_columns(df):
    df.columns = df.columns.str.capitalize()
    return df

# ------------------ 3️⃣ Feature Engineering ------------------
def feature_engineering(df):
    df.insert(8, "Total Marks", df["Maths"] + df["Science"] + df["English"])
    average = df[["Maths","Science","English"]].mean(axis=1)
    df.insert(9, "Average", average)
    df.insert(10, "Result", np.where(df["Average"]>=70, "Pass", "Fail"))
    return df

# ------------------ 4️⃣ Analysis ------------------
def classwise_average(df):
    return df.groupby("Class")["Total Marks"].mean()

def city_count(df):
    count_city = df["City"].value_counts()
    return count_city

def top_bottom_students(df):
    df.sort_values(by="Total Marks", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def gender_wise_average(df):
    return round(df.groupby("Gender")["Total Marks"].mean(),2)

def low_attendance_students(df):
    return df[df["Attendance"] < 75]

def highest_subject_scorers(df):
    subjects = ["Maths","Science","English"]
    return df[subjects].max()

def save_results(df, file_path):
    df["Grade"] = np.where(df["Average"] >= 80, "A",
                       np.where(df["Average"] >= 70, "B",
                                np.where(df["Average"] >= 60, "C", "F")))
    result = df[["Name","Class","Result","Grade"]]
    result.to_csv(file_path, index=False)

def figures(df):
    # 1️⃣ Average Marks per Class
    plt.figure(figsize=(8,6))
    class_avg = df.groupby("Class")["Average"].mean()
    plt.bar(class_avg.index, class_avg.values, color="#faa307")
    plt.title("Average Marks per Class")
    plt.xlabel("Class")
    plt.ylabel("Average Marks")
    plt.savefig("file1.png")
    plt.show()

    # 2️⃣ City-wise Distribution
    plt.figure(figsize=(8,6))
    city_count = df["City"].value_counts()
    plt.bar(city_count.index, city_count.values)
    plt.xticks(rotation=45)
    plt.title("Students per City")
    plt.show()

    # 3️⃣ Gender-wise Average
    plt.figure(figsize=(8,6))
    gender_avg = df.groupby("Gender")["Average"].mean()
    plt.bar(gender_avg.index, gender_avg.values, color="#9d0208")
    plt.title("Average Marks by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Average Marks")
    plt.savefig("file2.png")
    plt.show()

    # 4️⃣ Attendance vs Average Marks
    plt.figure(figsize=(8,6))
    plt.scatter(df["Attendance"], df["Average"], color="#d00000")
    plt.xlabel("Attendance")
    plt.ylabel("Average Marks")
    plt.title("Attendance vs Performance")
    plt.grid()
    plt.savefig("file3.png")
    plt.show()

    # 5️⃣ Student Performance (Full Width)
    plt.figure(figsize=(8,6))
    df_sorted = df.sort_values("Total Marks")
    plt.barh(df_sorted["Name"], df_sorted["Total Marks"], color="#dc2f02")
    plt.xlabel("Total Marks")
    plt.ylabel("Name")
    plt.title("Overall Student Performance")
    plt.savefig("file4.png")
    plt.show()

# ------------------ 5️⃣ Main Execution ------------------
def main():
    fd = load_and_clean_data("students.csv")
    fd = prepare_columns(fd)        
    fd = feature_engineering(fd)

    print(fd)
    print(classwise_average(fd))
    print(city_count(fd))

    fd = top_bottom_students(fd)
    print(fd)
    print(fd[:3])

    print(gender_wise_average(fd))
    print(low_attendance_students(fd))
    print(highest_subject_scorers(fd))

    save_results(fd, "result.csv")
    figures(fd)

# Run the project
if __name__ == "__main__":
    main()
