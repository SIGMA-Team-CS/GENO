
        # وبنظبط ألوان السكرول (  في الملف الرئيسي center_frame اللي هو) parent بنمرر الـ  
import customtkinter as ctk

class HelpPage(ctk.CTkScrollableFrame):
    def __init__(self, parent):
        # وبنظبط ألوان السكرول (  في الملف الرئيسي center_frame اللي هو) parent بنمرر الـ 
        super().__init__(parent,
                         fg_color="transparent",
                         scrollbar_button_color="#1F1F24",
                         scrollbar_button_hover_color="#2E2E36")

        # التحكم في العرض
        self.content_wrapper = ctk.CTkFrame(self, fg_color="transparent")
        self.content_wrapper.pack(fill="x", padx=80, pady=(35, 20))

        # عنوان الصفحة الرئيسي
        ctk.CTkLabel(self.content_wrapper,
                     text="Help & Voice Guide",
                     font=("Segoe UI", 24, "bold"),
                     text_color="#FFFFFF").pack(anchor="w", pady=(0, 4))

        ctk.CTkLabel(self.content_wrapper,
                    text="Learn how to control your Linux environment naturally using GENO.",
                    font=("Segoe UI", 12),
                    text_color="#6E6E77").pack(anchor="w", pady=(0, 22))

        # الكارت الأول: أوامر التحكم في النظام والتطبيقات
        self.create_help_card(badge_text="SYSTEM & APPS",
                              title_text="Essential Voice Commands",
                              items_list=[
                                            ('"Open Firefox / Terminal"', "Launches your installed Linux applications instantly"),
                                            ('"System Status / CPU"', "Checks active resources and Linux environment health"),
                                            ('"Create folder [Name]"', "Creates a new directory in your current workspace")
                                         ]
                                         )

        # الكارت الثاني: اختصارات سريعة والخصوصية
        self.create_help_card(badge_text="CONTROLS & PRIVACY",
                              title_text="Shortcuts & Audio Processing",
                              items_list=[
                                            ("Spacebar / Center Orb", "Toggle voice listening between active and paused modes"),
                                            ("Local Processing", "All voice recognition runs locally on your Linux machine")
                                         ]
                                         )

    def create_help_card(self, badge_text, title_text, items_list):
       #جوه الحاوية المتسنترة GENO دالة لبناء كروت الشرح بنفس تصميم 
        card = ctk.CTkFrame(self.content_wrapper,
                            fg_color="#111114",
                            corner_radius=12,
                            border_width=1,
                            border_color="#232329")
        card.pack(fill="x", pady=(0, 40))

        header_row = ctk.CTkFrame(card, 
                                  fg_color="transparent")
        header_row.pack(fill="x", padx=20, pady=(16, 10))

        ctk.CTkLabel(header_row,
                     text=f"●  {badge_text}",
                     font=("Segoe UI", 9, "bold"),
                     text_color="#FF453A").pack(anchor="w")

        ctk.CTkLabel(header_row,
                     text=title_text,
                     font=("Segoe UI", 15, "bold"),
                     text_color="#F5F5F7").pack(anchor="w", pady=(2, 0))

        for cmd_key, cmd_desc in items_list:
            row = ctk.CTkFrame(card, 
                               fg_color="#16161A", 
                               corner_radius=8)
            row.pack(fill="x", padx=20, pady=(0, 8))

            ctk.CTkLabel(row,
                         text=cmd_key,
                         font=("Consolas", 11, "bold"),
                         text_color="#FF6B5E").pack(side="left", padx=14, pady=9)

            ctk.CTkLabel(row,
                         text=cmd_desc,
                         font=("Segoe UI", 11),
                         text_color="#A1A1AA").pack(side="right", padx=14, pady=9)

        ctk.CTkFrame(card, height=8, fg_color="transparent").pack()